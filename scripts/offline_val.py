"""Offline action error of every checkpoint of a run, on the held-out and training episodes.

For each checkpoint in <run>/train/checkpoints/<step>/pretrained_model:
  - load the policy and its saved pre-processor (same normalization as training);
  - run it in eval mode (ACT then uses a zero latent, exactly as at deployment, and no dropout);
  - compare the predicted action chunk with the ground-truth chunk, ignoring padded steps.

Metrics (in normalized action space, like the training l1_loss):
  val_l1          mean |error| over the whole chunk, held-out episodes (never trained on by any run)
  val_l1_first    same, first action of the chunk only (the one executed first)
  train_l1(_first) the same on up to `max_train_frames` frames sampled from this run's training episodes

Note: the training log's l1_loss is computed in train mode (VAE posterior latent + dropout),
so it is not directly comparable with these numbers; train_l1 here is the eval-mode counterpart.

Writes <run>/val_curve.csv. Usage: python scripts/offline_val.py --run-dir outputs/runs/n10_s1
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from common import disable_power_throttling, load_config, read_json  # noqa: E402

disable_power_throttling()   # Windows throttles windowless background processes (see common.py)

COLS = ["step", "val_l1", "val_l1_first", "train_l1", "train_l1_first", "n_val_frames", "n_train_frames_sampled"]


def preload(dataset, indices: list[int] | None, batch_size: int) -> list[dict]:
    """Decode the frames once (raw, on CPU) so every checkpoint sees identical batches."""
    from torch.utils.data import DataLoader, Subset

    ds = Subset(dataset, indices) if indices is not None else dataset
    return list(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0))


@torch.no_grad()
def chunk_errors(policy, preprocessor, batches: list[dict], camera_keys: list[str]) -> tuple[float, float, int]:
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    tot, tot_first, n_valid, n_valid_first, n_frames = 0.0, 0.0, 0, 0, 0
    for raw in batches:
        batch = dict(raw)
        for k in camera_keys:
            if k in batch and batch[k].dtype == torch.uint8:
                batch[k] = batch[k].to(torch.float32) / 255.0
        batch = preprocessor(batch)
        if policy.config.image_features:
            batch[OBS_IMAGES] = [batch[k] for k in policy.config.image_features]
        actions_hat, _ = policy.model(batch)
        err = (batch[ACTION] - actions_hat).abs()                 # (B, chunk, action_dim)
        valid = (~batch["action_is_pad"]).unsqueeze(-1).float()   # (B, chunk, 1)
        tot += float((err * valid).sum())
        n_valid += int(valid.sum()) * err.shape[-1]
        tot_first += float((err[:, 0] * valid[:, 0]).sum())
        n_valid_first += int(valid[:, 0].sum()) * err.shape[-1]
        n_frames += err.shape[0]
    return tot / max(n_valid, 1), tot_first / max(n_valid_first, 1), n_frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    run_dir = Path(a.run_dir)
    man = read_json(run_dir / "manifest.json")
    cfg = load_config()
    ov = cfg["offline_val"]
    repo, rev = man["dataset_repo_id"], man["dataset_revision"]
    ckpts = sorted((p for p in (run_dir / "train" / "checkpoints").iterdir()
                    if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    if not ckpts:
        print("no checkpoints found", file=sys.stderr)
        return 1

    meta = LeRobotDatasetMetadata(repo, revision=rev)
    first_cfg = PreTrainedConfig.from_pretrained(ckpts[0] / "pretrained_model")
    delta = resolve_delta_timestamps(first_cfg, meta)
    camera_keys = meta.camera_keys

    val_ds = LeRobotDataset(repo, revision=rev, episodes=man["holdout_episodes"], delta_timestamps=delta)
    train_ds = LeRobotDataset(repo, revision=rev, episodes=man["train_episodes"], delta_timestamps=delta)
    g = torch.Generator().manual_seed(ov["seed"])
    n_train = min(len(train_ds), ov["max_train_frames"])
    train_idx = sorted(torch.randperm(len(train_ds), generator=g)[:n_train].tolist())
    val_batches = preload(val_ds, None, ov["batch_size"])
    train_batches = preload(train_ds, train_idx, ov["batch_size"])
    print(f"held-out frames {len(val_ds)}, training frames sampled {n_train}/{len(train_ds)}, "
          f"{len(ckpts)} checkpoints, device {a.device}", flush=True)

    rows = []
    for ck in ckpts:
        path = ck / "pretrained_model"
        pcfg = PreTrainedConfig.from_pretrained(path)
        pcfg.pretrained_path = path
        pcfg.device = a.device
        policy = make_policy(cfg=pcfg, ds_meta=meta)
        policy.eval()
        pre, _ = make_pre_post_processors(policy_cfg=pcfg, pretrained_path=path,
                                          preprocessor_overrides={"device_processor": {"device": a.device}})
        v, v1, nv = chunk_errors(policy, pre, val_batches, camera_keys)
        t, t1, nt = chunk_errors(policy, pre, train_batches, camera_keys)
        rows.append({"step": int(ck.name), "val_l1": v, "val_l1_first": v1, "train_l1": t, "train_l1_first": t1,
                     "n_val_frames": nv, "n_train_frames_sampled": nt})
        print(f"step {int(ck.name):>6}: val_l1 {v:.4f} (first {v1:.4f})  train_l1 {t:.4f} (first {t1:.4f})",
              flush=True)
        del policy, pre
        if a.device == "cuda":
            torch.cuda.empty_cache()

    with open(run_dir / "val_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
