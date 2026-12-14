# ROBOSTACK

**RoboStack** is a standalone Physical AI & Robotics framework with **zero `lerobot` dependency**. It provides end-to-end dataset management (v2.1 & v3.0), 25 imitation/VLA/RL policies, SigLIP & SmolVLM2 vision-language backbones, mixed-precision training, offline & simulation evaluation, TorchScript/ONNX export, ROS 2 recording/inference with safety guardrails, and remote async policy serving.

---

## Key Features

- **Zero `lerobot` Dependency:** Pure PyTorch + TorchVision + HuggingFace `transformers` + `safetensors` + `pyarrow` + `av`. Runs in any standard Python `venv` (no Conda required).
- **25 Built-in Policies (Model Zoo):**
  - **Imitation Learning:** `act`, `diffusion`, `vqbet`, `multi_task_dit`
  - **Lightweight & Vision-Language-Action (VLA):** `vlm_action`, `smolvla` (supports `resnet18`, **SigLIP**, and **SmolVLM2**), `xvla`, `evo1`, `eo1`, `fastwam`, `octo`, `pi0`, `pi05`, `pi0_fast`, `groot`, `openvla`, `molmoact2`, `vla_jepa`, `lingbot_va`, `wall_x`, `rtc`, `rdt_1b`, `spatialvla`
  - **RL / Control:** `tdmpc`, `gaussian_actor`
- **Dataset Engine & Auto-QA (`v2.1` & `v3.0`):**
  - Handles mixed camera resolutions natively (automatic resize/letterbox), `h264`/`av1`/multi-codec decoding via `pyav`, streaming datasets, augmentation, and v2.1 → v3.0 conversion.
  - Built-in dataset surgery & Auto-QA (`inspect`, `audit`, `delete-episodes`, `trim-episode`, `merge`, `split`, `remove-cameras`, `recompute-stats`).
- **Training & Evaluation:**
  - `bf16` / `fp16` / `no` AMP precision, cosine/linear/constant LR schedulers, checkpoint saving & `--resume-from`, `--policy.*` CLI overrides, and external HuggingFace/LeRobot checkpoint inspection & weight loading.
  - Benchmark checkpoints (`action_mse`, `action_mae`, `per_joint_mae`, `chunk_smoothness`, `latency_ms`, `throughput_hz`) and Gymnasium/MuJoCo `sim-eval`.
- **Deployment & Hardware:**
  - TorchScript & ONNX export (`robostack export`)
  - ROS 2 YAML robot recording (`record`), live inference with `SafetyShield` (`infer`), and TCP + JPEG `Async PolicyServer` (`serve`).

---

## Installation

```bash
git clone https://github.com/sachinkhd/ROBOSTACK.git
cd ROBOSTACK
pip install -e .
```

Verify installation:

```bash
python tests/test_end_to_end.py
```

---

## CLI Reference (`robostack`)

| Command | Description |
| :--- | :--- |
| `robostack models` | List all 25 policies in the RoboStack Model Zoo |
| `robostack policy-schema <policy>` | Show all configurable `--policy.*` parameters for a policy |
| `robostack inspect <dataset>` | Inspect dataset metadata, cameras, codecs, and tasks |
| `robostack audit <dataset>` | Run Auto-QA audit (frozen frames, anomalies, stats) |
| `robostack delete-episodes` | Delete specific episodes into a new dataset |
| `robostack trim-episode` | Trim start/end frames of an episode |
| `robostack merge` | Merge two or more datasets |
| `robostack split` | Split dataset into train/val |
| `robostack remove-cameras` | Drop camera stream(s) from dataset |
| `robostack recompute-stats` | Recompute `meta/stats.json` in-place |
| `robostack convert-v21` | Convert LeRobot v2.1 dataset to RoboStack v3.0 |
| `robostack train` | Train any registered policy with `--policy.*` overrides |
| `robostack eval` | Evaluate & benchmark checkpoint(s) on a dataset |
| `robostack sim-eval` | Evaluate checkpoint in Gymnasium/MuJoCo or built-in sim |
| `robostack export` | Export checkpoint to TorchScript or ONNX |
| `robostack inspect-ckpt` | Inspect external HF/LeRobot or RoboStack checkpoint |
| `robostack hub` | Push or pull datasets/models on HuggingFace Hub |
| `robostack record` | Record episodes from a ROS 2 robot YAML profile |
| `robostack infer` | Run live ROS 2 policy inference with `SafetyShield` |
| `robostack serve` | Start remote Async PolicyServer (TCP + JPEG) |

---

## Quickstart Examples

### 1. Train SmolVLA with Pretrained SigLIP Vision (`bf16`)
```bash
robostack train \
  --dataset /path/to/dataset \
  --policy smolvla \
  --precision bf16 \
  --steps 5000 \
  --batch-size 16 \
  --num-workers 4 \
  --save-freq 1000 \
  --policy.vision_backbone=siglip \
  --policy.hidden_dim=256 \
  --policy.num_layers=4 \
  --output-dir outputs/smolvla_siglip
```

### 2. Train SmolVLA with Full Pretrained SmolVLM2-500M (`SigLIP + SmolLM2`)
```bash
robostack train \
  --dataset /path/to/dataset \
  --policy smolvla \
  --precision bf16 \
  --steps 5000 \
  --batch-size 8 \
  --num-workers 4 \
  --save-freq 1000 \
  --policy.vlm_model_id=HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --policy.hidden_dim=512 \
  --policy.num_layers=6 \
  --output-dir outputs/smolvla_vlm2
```

### 3. Evaluate & Compare Checkpoints
```bash
robostack eval outputs/smolvla_siglip/checkpoint_001000 outputs/smolvla_siglip/checkpoint_last \
  --dataset /path/to/dataset \
  --samples 32
```

---

## Project Structure

```text
robostack/
├── robostack/
│   ├── cli.py                  # Unified CLI (20 subcommands)
│   ├── train.py                # Training loop (AMP bf16/fp16, schedulers, resume)
│   ├── eval.py                 # Offline & simulation evaluation
│   ├── export.py               # TorchScript & ONNX export
│   ├── infer.py                # Live ROS 2 inference
│   ├── async_infer.py          # Remote TCP + JPEG PolicyServer
│   ├── dagger.py               # Human-in-the-loop DAgger support
│   ├── rl.py                   # Offline/online RL utilities
│   ├── hub.py                  # HuggingFace Hub push/pull
│   ├── data/                   # Dataset loader, streaming, recorder, schema, Auto-QA tools
│   ├── policies/               # 25 policies, Model Zoo, SigLIP/SmolVLM2, pretrained loader
│   ├── processor/              # Preprocessing & normalization pipelines
│   ├── robots/                 # Robot base & ROS 2 interface
│   └── safety/                 # SafetyShield guardrails
├── tests/
│   └── test_end_to_end.py      # Full 25-policy end-to-end verification suite
└── pyproject.toml
```
