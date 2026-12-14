"""Unified CLI for RoboStack: record, dataset tools, hub, train, infer, export."""

from __future__ import annotations

import argparse
import json
import time

from .async_infer import PolicyServer
from .dagger import DAggerLoop
from .data.augment import convert_v21_to_v30
from .data.recorder import DatasetWriter
from .data.tools import DatasetTools
from .eval import compare_checkpoints, evaluate_checkpoint, evaluate_sim
from .export import export_edge
from .hub import pull_from_hub, push_to_hub
from .policies import POLICY_REGISTRY, get_policy_schema, inspect_external_checkpoint, list_models
from .robots import ROS2Robot, RobotConfig
from .safety.guardrails import SafetyConfig
from .train import train as run_train


def _run_record(args: argparse.Namespace) -> None:
    rcfg = RobotConfig.from_yaml(args.robot)
    robot = ROS2Robot(rcfg)
    robot.connect()
    cam_shapes = {k: (args.height, args.width) for k in rcfg.cameras}
    writer = DatasetWriter(
        root=args.out,
        fps=args.fps,
        state_dim=len(rcfg.joint_order) or 7,
        action_dim=len(rcfg.joint_order) or 7,
        camera_shapes=cam_shapes,
        robot_type=rcfg.robot_name,
    )
    import cv2

    try:
        for ep in range(args.episodes):
            print(f"[record] Episode {ep + 1}/{args.episodes} starting...")
            n_frames = int(args.duration * args.fps)
            period = 1.0 / args.fps
            for _ in range(n_frames):
                t0 = time.perf_counter()
                imgs, state, leader = robot.get_observation()
                act = leader if leader is not None else state
                resized = {
                    k: cv2.resize(imgs[k], (args.width, args.height))
                    if k in imgs
                    else __import__("numpy").zeros((args.height, args.width, 3), dtype=__import__("numpy").uint8)
                    for k in cam_shapes
                }
                writer.add_frame(state=state, action=act, images=resized)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
            writer.save_episode(task=args.task)
        out = writer.finalize()
        print(f"Saved dataset to {out}")
    finally:
        robot.disconnect()


def _run_infer(args: argparse.Namespace) -> None:
    rcfg = RobotConfig.from_yaml(args.robot)
    robot = ROS2Robot(rcfg)
    robot.connect()
    dagger = DAggerLoop(
        robot=robot,
        checkpoint_dir=args.checkpoint,
        recovery_dataset_dir=args.recovery_out,
        task=args.task,
        fps=args.fps,
        safety=SafetyConfig(max_step_delta=args.max_delta),
    )
    period = 1.0 / args.fps
    try:
        for step in range(args.steps):
            t0 = time.perf_counter()
            dagger.step_once()
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nInference stopped.")
    finally:
        rec = dagger.finalize_recovery()
        if rec:
            print(f"Saved recovery dataset to {rec}")
        robot.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(prog="robostack", description="RoboStack Physical AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect dataset metadata and cameras")
    p_insp.add_argument("dataset")

    p_aud = sub.add_parser("audit", help="Run Auto-QA audit on dataset")
    p_aud.add_argument("dataset")
    p_aud.add_argument("--spike-threshold", type=float, default=1.0)
    p_aud.add_argument("--static-frames", type=int, default=45)

    p_del = sub.add_parser("delete-episodes", help="Delete specific episodes into a new dataset")
    p_del.add_argument("dataset")
    p_del.add_argument("--episodes", type=int, nargs="+", required=True)
    p_del.add_argument("--out", required=True)

    p_trim = sub.add_parser("trim-episode", help="Trim start/end frames of an episode")
    p_trim.add_argument("dataset")
    p_trim.add_argument("--episode", type=int, required=True)
    p_trim.add_argument("--start", type=int, default=0)
    p_trim.add_argument("--end", type=int, default=None)
    p_trim.add_argument("--out", required=True)

    p_mrg = sub.add_parser("merge", help="Merge two or more datasets")
    p_mrg.add_argument("datasets", nargs="+")
    p_mrg.add_argument("--out", required=True)

    p_spl = sub.add_parser("split", help="Split dataset into train/val")
    p_spl.add_argument("dataset")
    p_spl.add_argument("--val-ratio", type=float, default=0.1)
    p_spl.add_argument("--out", required=True)

    p_rc = sub.add_parser("remove-cameras", help="Drop camera stream(s) from dataset")
    p_rc.add_argument("dataset")
    p_rc.add_argument("--cameras", nargs="+", required=True)
    p_rc.add_argument("--out", required=True)

    p_rs = sub.add_parser("recompute-stats", help="Recompute meta/stats.json in-place")
    p_rs.add_argument("dataset")

    p_mod = sub.add_parser("models", help="List RoboStack Model Zoo (25 latest VLA & imitation models)")
    p_mod.add_argument("--implemented", action="store_true", help="Show only ready-to-train policies")
    p_mod.add_argument("--max-vram", type=int, default=None)

    p_ick = sub.add_parser("inspect-ckpt", help="Inspect external HF/LeRobot or RoboStack checkpoint")
    p_ick.add_argument("checkpoint")

    p_ps = sub.add_parser("policy-schema", help="List all configurable parameters for a policy")
    p_ps.add_argument("policy", choices=sorted(POLICY_REGISTRY.keys()))

    p_exp = sub.add_parser("export", help="Export checkpoint to TorchScript or ONNX")
    p_exp.add_argument("checkpoint")
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--format", default="torchscript", choices=["torchscript", "onnx"])

    p_ev = sub.add_parser("eval", help="Evaluate & benchmark checkpoint(s) on a dataset")
    p_ev.add_argument("checkpoints", nargs="+")
    p_ev.add_argument("--dataset", required=True)
    p_ev.add_argument("--samples", type=int, default=16)

    p_sev = sub.add_parser("sim-eval", help="Evaluate checkpoint in Gymnasium/MuJoCo or built-in sim")
    p_sev.add_argument("checkpoint")
    p_sev.add_argument("--env", default="robostack/Reach7DOF-v0")
    p_sev.add_argument("--episodes", type=int, default=5)
    p_sev.add_argument("--max-steps", type=int, default=50)
    p_sev.add_argument("--task", default="perform task")

    p_hub = sub.add_parser("hub", help="Push or pull datasets/models on HuggingFace Hub")
    p_hub.add_argument("action", choices=["push", "pull"])
    p_hub.add_argument("--repo-id", required=True)
    p_hub.add_argument("--local-dir", required=True)
    p_hub.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    p_hub.add_argument("--private", action="store_true")

    p_rec = sub.add_parser("record", help="Record episodes from a ROS 2 robot YAML profile")
    p_rec.add_argument("--robot", required=True, help="Path to robot YAML (e.g. piper.yaml)")
    p_rec.add_argument("--out", required=True)
    p_rec.add_argument("--task", default="perform task")
    p_rec.add_argument("--episodes", type=int, default=5)
    p_rec.add_argument("--duration", type=float, default=10.0)
    p_rec.add_argument("--fps", type=int, default=30)
    p_rec.add_argument("--width", type=int, default=640)
    p_rec.add_argument("--height", type=int, default=480)

    p_inf = sub.add_parser("infer", help="Run live ROS 2 policy inference with SafetyShield")
    p_inf.add_argument("--robot", required=True, help="Path to robot YAML")
    p_inf.add_argument("--checkpoint", required=True)
    p_inf.add_argument("--task", default="perform task")
    p_inf.add_argument("--fps", type=int, default=30)
    p_inf.add_argument("--steps", type=int, default=900)
    p_inf.add_argument("--max-delta", type=float, default=0.15)
    p_inf.add_argument("--recovery-out", default="./outputs/dagger_recovery")

    p_srv = sub.add_parser("serve", help="Start remote Async PolicyServer (TCP + JPEG)")
    p_srv.add_argument("checkpoint")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=5555)

    p_cv21 = sub.add_parser("convert-v21", help="Convert LeRobot v2.1 dataset to RoboStack v3.0")
    p_cv21.add_argument("--src", required=True)
    p_cv21.add_argument("--out", required=True)

    p_tr = sub.add_parser("train", help="Train any registered RoboStack policy")
    p_tr.add_argument("--dataset", required=True)
    p_tr.add_argument("--policy", default="vlm_action", choices=sorted(POLICY_REGISTRY.keys()))
    p_tr.add_argument("--output-dir", default="./outputs/robostack_run")
    p_tr.add_argument("--steps", type=int, default=100)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--chunk-size", type=int, default=30)
    p_tr.add_argument("--image-size", type=int, nargs=2, default=[256, 256])
    p_tr.add_argument("--save-freq", type=int, default=0)
    p_tr.add_argument("--resume-from", default=None)
    p_tr.add_argument("--pretrained", default=None)
    p_tr.add_argument("--precision", default="no", choices=["no", "fp16", "bf16"])
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--num-workers", type=int, default=0)
    p_tr.add_argument("--augment", action="store_true")

    args, unknown = parser.parse_known_args()
    policy_overrides = {}
    for tok in unknown:
        if tok.startswith("--policy.") and "=" in tok:
            k, v = tok[len("--policy.") :].split("=", 1)
            try:
                policy_overrides[k] = json.loads(v)
            except Exception:
                policy_overrides[k] = v
        else:
            parser.error(f"unrecognized arguments: {tok}")
    if args.cmd == "inspect":
        print(json.dumps(DatasetTools.inspect(args.dataset), indent=2))
    elif args.cmd == "audit":
        print(json.dumps(DatasetTools.audit(args.dataset, args.spike_threshold, args.static_frames), indent=2))
    elif args.cmd == "delete-episodes":
        print(DatasetTools.delete_episodes(args.dataset, args.episodes, args.out))
    elif args.cmd == "trim-episode":
        print(DatasetTools.trim_episode(args.dataset, args.episode, args.start, args.end, args.out))
    elif args.cmd == "merge":
        print(DatasetTools.merge(args.datasets, args.out))
    elif args.cmd == "split":
        tr, va = DatasetTools.split(args.dataset, args.val_ratio, args.out)
        print(json.dumps({"train": str(tr), "val": str(va)}, indent=2))
    elif args.cmd == "remove-cameras":
        print(DatasetTools.remove_cameras(args.dataset, args.cameras, args.out))
    elif args.cmd == "recompute-stats":
        print(DatasetTools.recompute_stats(args.dataset))
    elif args.cmd == "models":
        print(json.dumps(list_models(max_vram_gb=args.max_vram, only_implemented=args.implemented), indent=2))
    elif args.cmd == "inspect-ckpt":
        print(json.dumps(inspect_external_checkpoint(args.checkpoint), indent=2))
    elif args.cmd == "policy-schema":
        print(json.dumps(get_policy_schema(args.policy), indent=2))
    elif args.cmd == "export":
        print(export_edge(args.checkpoint, args.out, fmt=args.format))
    elif args.cmd == "eval":
        if len(args.checkpoints) == 1:
            print(json.dumps(evaluate_checkpoint(args.checkpoints[0], args.dataset, max_samples=args.samples), indent=2))
        else:
            print(json.dumps(compare_checkpoints(args.checkpoints, args.dataset, max_samples=args.samples), indent=2))
    elif args.cmd == "sim-eval":
        print(json.dumps(evaluate_sim(args.checkpoint, env_id=args.env, n_episodes=args.episodes, max_steps=args.max_steps, task=args.task), indent=2))
    elif args.cmd == "hub":
        if args.action == "push":
            print(push_to_hub(args.local_dir, args.repo_id, repo_type=args.repo_type, private=args.private))
        else:
            print(pull_from_hub(args.repo_id, args.local_dir, repo_type=args.repo_type))
    elif args.cmd == "record":
        _run_record(args)
    elif args.cmd == "infer":
        _run_infer(args)
    elif args.cmd == "serve":
        PolicyServer(args.checkpoint, host=args.host, port=args.port).start(background=False)
    elif args.cmd == "convert-v21":
        print(convert_v21_to_v30(args.src, args.out))
    elif args.cmd == "train":
        print(
            run_train(
                args.dataset,
                args.output_dir,
                policy_type=args.policy,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                chunk_size=args.chunk_size,
                image_size=(args.image_size[0], args.image_size[1]),
                save_freq=args.save_freq,
                resume_from=args.resume_from,
                pretrained=args.pretrained,
                precision=args.precision,
                seed=args.seed,
                num_workers=args.num_workers,
                augment=args.augment,
                policy_overrides=policy_overrides,
            )
        )


if __name__ == "__main__":
    main()
