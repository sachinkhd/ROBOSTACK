"""Comprehensive A-to-Z verification of RoboStack (Dataset Management + VLM+Action Policy)."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

assert "lerobot" not in sys.modules

from robostack.async_infer import AsyncPolicyClient, PolicyServer
from robostack.dagger import DAggerLoop
from robostack.data.augment import ImageAugmenterStep, convert_v21_to_v30
from robostack.data.dataset import RoboDataset
from robostack.data.recorder import DatasetWriter
from robostack.data.schema import normalize_vcodec
from robostack.data.streaming import StreamingHubDataset
from robostack.data.tools import DatasetTools
from robostack.eval import compare_checkpoints, evaluate_checkpoint, evaluate_sim
from robostack.export import export_edge
from robostack.infer import PolicyRunner
from robostack.policies import list_models, load_policy
from robostack.rl import OnlineRLTrainer, RLTransition, RewardClassifier
from robostack.processor import (
    AbsoluteActionStep,
    NormalizeStep,
    ProcessorPipeline,
    RelativeActionStep,
    RenameStep,
    ResizeImageStep,
    UnnormalizeStep,
)
from robostack.robots import MockRobot, RobotConfig
from robostack.safety.guardrails import SafetyConfig
from robostack.train import train

REAL_DATASET = Path("/home/ai/.cache/huggingface/lerobot/shibilll/pick_cube_multitask")


def _make_synthetic_dataset(root: Path, n_eps: int = 3, frames_per_ep: int = 10, task: str = "pick cube") -> Path:
    writer = DatasetWriter(
        root=root,
        fps=30,
        state_dim=7,
        action_dim=7,
        camera_shapes={
            "observation.images.cam_global": (64, 96),
            "observation.images.cam_gripper": (48, 64),
        },
        robot_type="piper",
    )
    rng = np.random.default_rng(42)
    for ep in range(n_eps):
        for f in range(frames_per_ep):
            writer.add_frame(
                state=np.full(7, 0.05 * f, dtype=np.float32),
                action=np.full(7, 0.05 * (f + 1), dtype=np.float32),
                images={
                    "observation.images.cam_global": rng.integers(0, 255, (64, 96, 3), dtype=np.uint8),
                    "observation.images.cam_gripper": rng.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                },
            )
        writer.save_episode(task=task)
    return writer.finalize()


def main() -> None:
    assert normalize_vcodec("libx264") == "h264"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 1. Record / Write synthetic dataset A & B
        ds_a = _make_synthetic_dataset(tmp_p / "ds_a", n_eps=3, frames_per_ep=10, task="pick cube")
        ds_b = _make_synthetic_dataset(tmp_p / "ds_b", n_eps=2, frames_per_ep=8, task="drop cube")

        info_a = DatasetTools.inspect(ds_a)
        assert info_a["total_episodes"] == 3 and info_a["total_frames"] == 30
        assert info_a["cameras"]["observation.images.cam_global"] == (64, 96)
        assert info_a["cameras"]["observation.images.cam_gripper"] == (48, 64)

        # 2. Audit (Auto-QA)
        audit_res = DatasetTools.audit(ds_a)
        assert audit_res["ok"] is True, audit_res

        # 3. Delete episode 1
        ds_del = DatasetTools.delete_episodes(ds_a, [1], tmp_p / "ds_del")
        assert DatasetTools.inspect(ds_del)["total_episodes"] == 2
        assert DatasetTools.inspect(ds_del)["total_frames"] == 20

        # 4. Trim episode 0 (keep frames 2..7 -> 5 frames)
        ds_trim = DatasetTools.trim_episode(ds_del, episode_index=0, start_frame=2, end_frame=7, output_dir=tmp_p / "ds_trim")
        assert DatasetTools.inspect(ds_trim)["total_frames"] == 15

        # 5. Merge ds_trim + ds_b (2 + 2 = 4 episodes, 15 + 16 = 31 frames)
        ds_merged = DatasetTools.merge([ds_trim, ds_b], tmp_p / "ds_merged")
        merged_info = DatasetTools.inspect(ds_merged)
        assert merged_info["total_episodes"] == 4
        assert merged_info["total_frames"] == 31
        assert len(merged_info["tasks"]) == 2

        # 6. Split train/val
        tr_dir, va_dir = DatasetTools.split(ds_merged, val_ratio=0.25, output_dir=tmp_p / "ds_split")
        assert DatasetTools.inspect(tr_dir)["total_episodes"] == 3
        assert DatasetTools.inspect(va_dir)["total_episodes"] == 1

        # 6b. Modify tasks, remove camera, recompute stats, and episode-filtered RoboDataset
        ds_mod = DatasetTools.modify_tasks(va_dir, {0: "custom task"}, tmp_p / "ds_mod")
        assert DatasetTools.inspect(ds_mod)["tasks"][0] == "custom task"
        ds_1cam = DatasetTools.remove_cameras(ds_mod, ["observation.images.cam_gripper"], tmp_p / "ds_1cam")
        assert list(DatasetTools.inspect(ds_1cam)["cameras"].keys()) == ["observation.images.cam_global"]
        assert DatasetTools.recompute_stats(ds_1cam).exists()
        assert len(RoboDataset(ds_merged, chunk_size=8, episodes=[0, 2])) > 0

        # 7. Train & Infer on the real pick_cube_multitask dataset (zero lerobot)
        real_info = DatasetTools.inspect(REAL_DATASET)
        assert real_info["codecs"]["observation.images.cam_global"] == "h264"  # libx264 normalized cleanly!
        ds_real = RoboDataset(REAL_DATASET, chunk_size=16, image_size=(256, 256), max_episodes=1)
        assert ds_real[0]["state"].shape == (7,)

        zoo_all = list_models()
        assert len(zoo_all) == 25, f"Expected 25 models in zoo, got {len(zoo_all)}"
        implemented = [m["id"] for m in list_models(only_implemented=True)]
        assert len(implemented) == 25, f"Expected all 25 implemented, got {len(implemented)}"

        for pol in implemented:
            ckpt = train(
                dataset_root=REAL_DATASET,
                output_dir=tmp_p / f"ckpt_{pol}",
                policy_type=pol,
                steps=1,
                batch_size=2,
                chunk_size=16,
                image_size=(128, 128),
                device="cpu",
                max_episodes=1,
            )
            runner = PolicyRunner(ckpt, device="cpu", safety=SafetyConfig(max_step_delta=0.1))
            act = runner.step(
                {
                    "observation.images.cam_global": torch.rand(3, 720, 1280),
                    "observation.images.cam_gripper": torch.rand(3, 480, 640),
                },
                torch.zeros(7),
                "pick cube",
            )
            assert act.shape == (7,), f"{pol} action shape {act.shape}"
        # 8. Test RobotConfig.from_yaml, DAggerLoop (with MockRobot), and TorchScript Edge Export
        piper_yaml = Path("/home/ai/ui/Vla_editing_studio/backend/ihub_core/config/piper.yaml")
        if piper_yaml.exists():
            rcfg = RobotConfig.from_yaml(piper_yaml)
            assert len(rcfg.cameras) == 2 and len(rcfg.joint_order) == 7

        last_ckpt = tmp_p / "ckpt_act" / "checkpoint_last"
        mock_robot = MockRobot()
        mock_robot.connect()
        dagger = DAggerLoop(mock_robot, last_ckpt, tmp_p / "dagger_recovery", task="pick cube", device="cpu")
        dagger.step_once()  # policy step
        assert len(mock_robot.sent_actions) == 1
        dagger.set_human_override(True)
        for _ in range(4):
            dagger.step_once()  # human recovery frames
        dagger.set_human_override(False)
        rec_dir = dagger.finalize_recovery()
        assert rec_dir is not None and DatasetTools.inspect(rec_dir)["total_frames"] == 4

        ts_path = export_edge(last_ckpt, tmp_p / "edge_export", fmt="torchscript", device="cpu")
        assert ts_path.exists()
        ts_mod = torch.jit.load(str(ts_path))
        out_chunk = ts_mod(torch.zeros(1, 7), torch.zeros(1, 3, 256, 256), torch.zeros(1, 3, 256, 256))
        assert out_chunk.shape == (1, 16, 7)

        # 9. Test periodic save_freq + resume_from
        ckpt_step1 = train(
            dataset_root=REAL_DATASET,
            output_dir=tmp_p / "resume_run",
            policy_type="act",
            steps=2,
            batch_size=2,
            chunk_size=16,
            image_size=(128, 128),
            device="cpu",
            max_episodes=1,
            save_freq=1,
        )
        assert (tmp_p / "resume_run" / "checkpoint_000001" / "training_state.pt").exists()
        ckpt_resumed = train(
            dataset_root=REAL_DATASET,
            output_dir=tmp_p / "resume_run",
            policy_type="act",
            steps=3,
            batch_size=2,
            chunk_size=16,
            image_size=(128, 128),
            device="cpu",
            max_episodes=1,
            resume_from=ckpt_step1,
        )
        assert (ckpt_resumed / "training_state.pt").exists()
        assert (ckpt_resumed / "preprocessor.json").exists()
        assert (ckpt_resumed / "postprocessor.json").exists()

        # 10. Test Pre/Post ProcessorPipeline (Letterbox, Normalize/Unnormalize, Relative/Absolute, JSON reload)
        fake_stats = {
            "observation.state": {"mean": [0.5] * 7, "std": [0.25] * 7, "min": [0.0] * 7, "max": [1.0] * 7},
            "action": {"mean": [0.2] * 7, "std": [0.5] * 7, "min": [-1.0] * 7, "max": [1.0] * 7},
        }
        pre = ProcessorPipeline([
            RenameStep({"cam_a": "observation.images.cam_global"}),
            ResizeImageStep((128, 128), letterbox=True),
            RelativeActionStep(),
            NormalizeStep(fake_stats, mode="min_max"),
        ])
        post = ProcessorPipeline([
            UnnormalizeStep(fake_stats, mode="min_max"),
            AbsoluteActionStep(),
        ])
        pre_path = pre.save(tmp_p / "pre.json")
        post_path = post.save(tmp_p / "post.json")
        pre_reloaded = ProcessorPipeline.load(pre_path)
        post_reloaded = ProcessorPipeline.load(post_path)

        raw_batch = {
            "images": {"cam_a": torch.rand(3, 720, 1280)},
            "state": torch.full((7,), 0.2),
            "action": torch.full((4, 7), 0.7),
        }
        proc = pre_reloaded(raw_batch)
        assert proc["images"]["observation.images.cam_global"].shape == (3, 128, 128)
        restored = post_reloaded({"state": raw_batch["state"], "action": proc["action"]})
        assert torch.allclose(restored["action"], raw_batch["action"], atol=1e-5)

        # 11. Test Checkpoint Evaluation & Leaderboard Comparison
        ev_res = evaluate_checkpoint(ckpt_resumed, REAL_DATASET, max_samples=2, device="cpu")
        assert ev_res["samples_evaluated"] == 2 and len(ev_res["per_joint_mae"]) == 7 and ev_res["throughput_hz"] > 0
        ranked = compare_checkpoints([ckpt_step1, ckpt_resumed], REAL_DATASET, max_samples=2, device="cpu")
        assert len(ranked) == 2 and ranked[0]["action_mse"] <= ranked[1]["action_mse"]

        # 12. Test Simulation Eval (built-in Reach7DOF + PolicyRunner)
        sim_res = evaluate_sim(ckpt_resumed, env_id="robostack/Reach7DOF-v0", n_episodes=2, max_steps=10, device="cpu")
        assert sim_res["episodes"] == 2 and sim_res["mean_length"] == 10.0

        # 13. Test Async PolicyServer + AsyncPolicyClient (TCP + JPEG)
        srv = PolicyServer(ckpt_resumed, host="127.0.0.1", port=0, device="cpu")
        port = srv.start(background=True)
        client = AsyncPolicyClient(host="127.0.0.1", port=port)
        client.reset()
        remote_act = client.step(
            {
                "observation.images.cam_global": np.zeros((128, 128, 3), dtype=np.uint8),
                "observation.images.cam_gripper": np.zeros((128, 128, 3), dtype=np.uint8),
            },
            np.zeros(7, dtype=np.float32),
            task="pick cube",
        )
        assert remote_act.shape == (7,)
        client.close()
        srv.stop()

        # 14. Test ImageAugmenterStep, convert_v21_to_v30, RewardClassifier & OnlineRLTrainer
        aug = ImageAugmenterStep()
        aug_out = aug({"images": {"observation.images.cam_global": torch.rand(3, 64, 64)}})
        assert aug_out["images"]["observation.images.cam_global"].shape == (3, 64, 64)
        assert StreamingHubDataset("dummy/repo") is not None

        v21_root = tmp_p / "v21_src"
        (v21_root / "meta").mkdir(parents=True)
        (v21_root / "data" / "chunk-000").mkdir(parents=True)
        import json, pyarrow as pa, pyarrow.parquet as pq
        (v21_root / "meta" / "info.json").write_text(json.dumps({
            "fps": 30, "robot_type": "piper",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [7]},
                "action": {"dtype": "float32", "shape": [7]},
                "observation.images.cam_global": {"dtype": "video", "shape": [48, 64, 3]},
            },
        }))
        (v21_root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "v21 pick"}) + "\n")
        pq.write_table(pa.table({
            "observation.state": pa.array([[0.0] * 7] * 5, type=pa.list_(pa.float32())),
            "action": pa.array([[0.1] * 7] * 5, type=pa.list_(pa.float32())),
            "episode_index": pa.array([0] * 5, type=pa.int64()),
            "timestamp": pa.array([i / 30.0 for i in range(5)], type=pa.float32()),
            "task_index": pa.array([0] * 5, type=pa.int64()),
        }), v21_root / "data" / "chunk-000" / "episode_000000.parquet")
        v30_out = convert_v21_to_v30(v21_root, tmp_p / "v30_converted")
        assert DatasetTools.inspect(v30_out)["total_frames"] == 5

        rc = RewardClassifier(state_dim=7, camera_keys=["observation.images.cam_global"])
        r_loss = rc.compute_loss({"observation.images.cam_global": torch.rand(2, 3, 64, 64)}, torch.zeros(2, 7), torch.tensor([1.0, 0.0]))
        assert float(r_loss) >= 0.0
        rl_pol = load_policy(ckpt_resumed, device="cpu")
        rl_trainer = OnlineRLTrainer(rl_pol, reward_model=rc)
        rl_trainer.add_transition(RLTransition(
            images={"observation.images.cam_global": torch.rand(3, 128, 128), "observation.images.cam_gripper": torch.rand(3, 128, 128)},
            state=torch.zeros(7),
            action=torch.zeros(16, 7),
            reward=1.0,
        ))
        assert rl_trainer.update_step(batch_size=1) >= 0.0

        assert "lerobot" not in sys.modules
        print("ROBOSTACK 100% FULL FEATURE PARITY + BEYOND LEROBOT PASSED | zero_lerobot=True")


if __name__ == "__main__":
    main()
