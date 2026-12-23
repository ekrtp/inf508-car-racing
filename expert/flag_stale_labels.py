"""Mark DAgger frames (rounds 1 and 2) whose label came from the expert without recovery mode while the car was off the road.

The car is always drawn at the same place in the image, so the share of green pixels around it tells whether it stands on grass (about
0.0-0.14 on the road, 0.92 deep in the grass; threshold 0.5). train_bc.py drops the marked frames.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WINDOW = (60, 80, 38, 58)  # y0, y1, x0, x1
GRASS_FRAC_THRESHOLD = 0.5


def grass_fraction(obs: np.ndarray) -> np.ndarray:
    """obs: (N, 96, 96, 3) uint8 -> (N,) grass fraction in the calibrated window."""
    y0, y1, x0, x1 = WINDOW
    patch = obs[:, y0:y1, x0:x1, :3].astype(np.int16)
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    grass = (g - r > 20) & (g - b > 20)
    return grass.reshape(len(obs), -1).mean(axis=1)


def flag_shard(path: Path):
    d = np.load(path)
    obs = d["obs"]
    frac = grass_fraction(obs)
    stale = frac > GRASS_FRAC_THRESHOLD
    out_path = path.with_suffix("").with_suffix(".stale_mask.npy")
    np.save(out_path, stale)
    return len(obs), int(stale.sum()), out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    data = ap.parse_args().data_dir
    total_frames, total_stale = 0, 0
    for pattern in (f"{data}/dagger_round1/shard_*.npz", f"{data}/dagger_round2/shard_*.npz"):
        for p in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(p)
            n, n_stale, out_path = flag_shard(path)
            total_frames += n
            total_stale += n_stale
            print(f"{path.name}: {n_stale}/{n} frames flagged stale ({n_stale/n*100:.1f}%) -> {out_path.name}")
    print(f"\nTOTAL: {total_stale}/{total_frames} frames flagged stale ({total_stale/total_frames*100:.1f}%)")


if __name__ == "__main__":
    main()
