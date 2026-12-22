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
from torch.utils.data import DataLoader, random_split

import sys
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from agents.agent_A_imitation.dataset import BCDataset  # noqa: E402
from agents.agent_A_imitation.model import SmallCNN  # noqa: E402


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
    n_val = max(1, int(len(full_ds) * args.val_frac))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(0))
    print(f"dataset: {len(full_ds)} frames ({n_train} train / {n_val} val)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    device = torch.device(args.device)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "epoch_seconds"])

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
        print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss:.5f} val_loss={val_loss:.5f} time={dt:.1f}s")

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, dt])

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, ckpt_path)

    print(f"done. checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
