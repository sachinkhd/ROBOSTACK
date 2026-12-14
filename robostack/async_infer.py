"""Remote Async Inference Server & Client (zero extra dependencies, TCP + JPEG)."""

from __future__ import annotations

import json
import socket
import struct
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from .infer import PolicyRunner
from .safety.guardrails import SafetyConfig


def _send_msg(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    hdr_b = json.dumps(header).encode("utf-8")
    sock.sendall(struct.pack(">II", len(hdr_b), len(payload)) + hdr_b + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Tuple[dict, bytes]:
    hdr_len, pay_len = struct.unpack(">II", _recv_exact(sock, 8))
    hdr = json.loads(_recv_exact(sock, hdr_len).decode("utf-8"))
    pay = _recv_exact(sock, pay_len) if pay_len > 0 else b""
    return hdr, pay


class PolicyServer:
    """Serves any RoboStack policy over TCP for lightweight robot clients."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        host: str = "127.0.0.1",
        port: int = 5555,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        safety: Optional[SafetyConfig] = None,
    ) -> None:
        self.runner = PolicyRunner(checkpoint_dir, device=device, safety=safety)
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self, background: bool = False) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(4)
        self.port = self._sock.getsockname()[1]
        self._running = True
        if background:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()
        else:
            self._serve_loop()
        return self.port

    def _serve_loop(self) -> None:
        assert self._sock is not None
        self._sock.settimeout(0.2)
        while self._running:
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            while self._running:
                try:
                    hdr, payload = _recv_msg(conn)
                except Exception:
                    break
                op = hdr.get("op")
                if op == "reset":
                    self.runner.reset()
                    _send_msg(conn, {"ok": True})
                    continue
                if op == "step":
                    imgs: Dict[str, torch.Tensor] = {}
                    offset = 0
                    for cam_k, n_bytes in hdr.get("images", []):
                        jpg = np.frombuffer(payload[offset : offset + n_bytes], dtype=np.uint8)
                        offset += n_bytes
                        bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                        if bgr is not None:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            imgs[cam_k] = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                    state = torch.tensor(hdr["state"], dtype=torch.float32)
                    act = self.runner.step(imgs, state, task=hdr.get("task", ""))
                    _send_msg(conn, {"action": act.tolist()})

    def stop(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class AsyncPolicyClient:
    """Thin robot client streaming compressed camera JPEGs to a remote PolicyServer."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555) -> None:
        self.sock = socket.create_connection((host, port), timeout=10.0)

    def reset(self) -> None:
        _send_msg(self.sock, {"op": "reset"})
        _recv_msg(self.sock)

    def step(self, images_rgb: Dict[str, np.ndarray], state: np.ndarray, task: str = "") -> np.ndarray:
        encoded = []
        blobs = []
        for k, arr in images_rgb.items():
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                b = buf.tobytes()
                encoded.append([k, len(b)])
                blobs.append(b)
        _send_msg(
            self.sock,
            {"op": "step", "state": [float(x) for x in state], "task": task, "images": encoded},
            b"".join(blobs),
        )
        reply, _ = _recv_msg(self.sock)
        return np.asarray(reply["action"], dtype=np.float32)

    def close(self) -> None:
        self.sock.close()

