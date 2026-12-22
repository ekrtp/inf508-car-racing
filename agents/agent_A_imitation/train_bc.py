"""Behavior-cloning trainer for Agent A's CNN.

Checkpoints every epoch to runs/agent_A_bc/<run_name>/ckpt.pt (model + optimizer
+ epoch) and resumes automatically from it if present, so this can be killed
and restarted with the exact same command (see STATE.md for the convention).
Also writes runs/agent_A_bc/<run_name>/metrics.csv (one row per epoch: train
loss, val loss, wall time) for the learning-curve figure in the report.

Usage:
    python -m agents.agent_A_imitation.train_bc --data-glob "data/expert_bc/shard_*.npz" \
        --run-name bc_v1 --epochs 30
"""
import argparse
import csv
import glob
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import sys
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from agents.agent_A_imitation.dataset import BCDataset  # noqa: E402
from agents.agent_A_imitation.model import SmallCNN  # noqa: E402


def episode_split(full_ds: BCDataset, val_frac: float, seed: int = 0):
    """Split by EPISODE, not by frame (session 4 fix, per the owner's review:
    neighbouring frames within an episode are nearly identical, so a random
    per-frame split leaks near-duplicates into both train and val and hides
    overfitting -- holding out whole episodes is the honest version)."""
    n_episodes = len(full_ds.windows)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_episodes)
    n_val_eps = max(1, int(round(n_episodes * val_frac)))
    val_episodes = set(order[:n_val_eps].tolist())

    train_idx, val_idx = [], []
    for i, (ep_idx, _frame_idx) in enumerate(full_ds.index):
        (val_idx if ep_idx in val_episodes else train_idx).append(i)
    return Subset(full_ds, train_idx), Subset(full_ds, val_idx), n_episodes, len(val_episodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-glob", required=True, nargs="+", help="one or more glob patterns, e.g. "
                     "'data/expert_bc/shard_*.npz' 'data/dagger_round1/shard_*.npz'")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine",
                     help="cosine: CosineAnnealingLR over --epochs (session 4 fix, per the owner: bc_v3's val "
                          "loss was still falling at epoch 15 with a constant LR, likely undertrained)")
    ap.add_argument("--early-stop-patience", type=int, default=6,
                     help="stop if val_loss doesn't improve for this many epochs (0 disables)")
    args = ap.parse_args()

    run_dir = ROOT / "runs" / "agent_A_bc" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt.pt"
    metrics_path = run_dir / "metrics.csv"

    shard_paths = sorted(set(Path(p) for pattern in args.data_glob for p in glob.glob(pattern)))
    if not shard_paths:
        raise SystemExit(f"no shards matched {args.data_glob}")
    print(f"loading {len(shard_paths)} shards: {[p.name for p in shard_paths]}")

    full_ds = BCDataset(shard_paths)
    train_ds, val_ds, n_eps, n_val_eps = episode_split(full_ds, args.val_frac)
    print(f"dataset: {len(full_ds)} frames, {n_eps} episodes ({n_val_eps} held out for val) "
          f"-> {len(train_ds)} train / {len(val_ds)} val frames")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True,
                               persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, persistent_workers=args.num_workers > 0)

    device = torch.device(args.device)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
                 if args.lr_schedule == "cosine" else None)

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if scheduler is not None and "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_val_loss = ck.get("best_val_loss", float("inf"))
        epochs_since_improvement = ck.get("epochs_since_improvement", 0)
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_seconds"])

    loss_fn = torch.nn.MSELoss()

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        if scheduler is not None:
            scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_losses.append(loss_fn(pred, y).item())

        dt = time.perf_counter() - t0
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        cur_lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
              f"lr={cur_lr:.6f} time={dt:.1f}s")

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, cur_lr, dt])

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                "best_val_loss": best_val_loss, "epochs_since_improvement": epochs_since_improvement}
        if scheduler is not None:
            ckpt["scheduler"] = scheduler.state_dict()
        torch.save(ckpt, ckpt_path)

        if args.early_stop_patience > 0 and epochs_since_improvement >= args.early_stop_patience:
            print(f"early stop: val_loss hasn't improved for {epochs_since_improvement} epochs "
                  f"(best={best_val_loss:.5f})")
            break

    print(f"done. checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
