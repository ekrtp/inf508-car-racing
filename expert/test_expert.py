"""Quick test harness for the privileged expert controller (not a submission
agent; this is allowed to read env internals because it only generates
training data / measures expert quality, never used inside predict()).

Usage: python expert/test_expert.py --seeds selection --episodes 10
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import gymnasium as gym

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402


def run(seeds, max_steps=1000, params=None, verbose=True):
    env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    expert = PurePursuitExpert(params)
    rows = []
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            raw = env.unwrapped
            expert.reset(raw)
            total = 0.0
            lap_finished = False
            step = 0
            for step in range(1, max_steps + 1):
                action = expert.act(raw)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    lap_finished = bool(info.get("lap_finished", False))
                    break
            tile_frac = raw.tile_visited_count / max(1, len(raw.track))
            rows.append(dict(seed=seed, reward=total, frames=step, lap=lap_finished, tile_frac=tile_frac))
            if verbose:
                print(f"seed={seed} reward={total:.1f} frames={step} lap={lap_finished} tile_frac={tile_frac:.2f}")
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="selection")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=1000)
    args = ap.parse_args()

    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    seeds = seed_data[args.seeds][: args.episodes]

    t0 = time.perf_counter()
    rows = run(seeds, args.max_steps)
    dt = time.perf_counter() - t0

    rewards = np.array([r["reward"] for r in rows])
    laps = np.array([r["lap"] for r in rows])
    print(f"\n=== expert on {args.seeds} n={len(rows)} ===")
    print(f"reward mean={rewards.mean():.1f} std={rewards.std():.1f} min={rewards.min():.1f}")
    print(f"laps completed: {laps.mean()*100:.1f}% ({laps.sum()}/{len(laps)})")
    print(f"wall time {dt:.1f}s ({sum(r['frames'] for r in rows)/dt:.1f} steps/s)")
