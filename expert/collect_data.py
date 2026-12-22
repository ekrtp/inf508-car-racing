"""Collect (pixel observation, expert action) rollouts for Agent A's
behavior-cloning training. The REAL unmodified gym env is used (every frame
rendered): the final pixel-only agent will see every frame at inference, so
the imitation data must match that distribution exactly. (FastCarRacing's
render-skip trick is for the expert's own closed-loop no-pixel tuning, and
for Agent B's frame-skipped RL rollouts -- not for this script.)

Writes one shard per worker-chunk as an .npz with:
    obs   uint8  (T, 96, 96, 3)
    act   float32 (T, 3)
    seed  int32  (T,)          -- which episode each frame came from
    t     int32  (T,)          -- frame index within its episode
Episodes come from common/seeds.json's "train" split only (DAgger rounds
will also draw from "train"; selection/test are reserved for model choice
and final grading and must never appear in a training shard).

Usage:
    python expert/collect_data.py --start 0 --count 50 --out data/expert_bc/shard_0000.npz
    python expert/collect_data.py --params-file expert/best_params.json --start 50 --count 50 --out data/expert_bc/shard_0001.npz
"""
import argparse
import json
import os
import time
from pathlib import Path
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import gymnasium as gym

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402


def load_params(params_file: Path | None) -> ExpertParams:
    if params_file is None or not params_file.exists():
        return ExpertParams()
    data = json.loads(params_file.read_text())
    return ExpertParams(**data["params"])


def collect(seeds, params: ExpertParams, max_steps=1000, log_every=5):
    env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    expert = PurePursuitExpert(params)
    obs_buf, act_buf, seed_buf, t_buf = [], [], [], []
    ep_stats = []
    t0 = time.perf_counter()
    try:
        for i, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            raw = env.unwrapped
            expert.reset(raw)
            total = 0.0
            step = 0
            for step in range(max_steps):
                action = expert.act(raw)
                obs_buf.append(obs.copy())
                act_buf.append(action.copy())
                seed_buf.append(seed)
                t_buf.append(step)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            lap = bool(info.get("lap_finished", False))
            tile_frac = raw.tile_visited_count / max(1, len(raw.track))
            ep_stats.append(dict(seed=int(seed), reward=total, frames=step + 1, lap=lap, tile_frac=tile_frac))
            if (i + 1) % log_every == 0 or i == 0:
                dt = time.perf_counter() - t0
                print(f"[{i+1}/{len(seeds)}] seed={seed} reward={total:.1f} frames={step+1} "
                      f"lap={lap} tile_frac={tile_frac:.2f} | {sum(e['frames'] for e in ep_stats)/dt:.1f} fps collected")
    finally:
        env.close()
    return (
        np.array(obs_buf, dtype=np.uint8),
        np.array(act_buf, dtype=np.float32),
        np.array(seed_buf, dtype=np.int32),
        np.array(t_buf, dtype=np.int32),
        ep_stats,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="offset into common/seeds.json train list")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params-file", type=Path, default=ROOT / "expert" / "best_params.json")
    ap.add_argument("--seeds-file", type=Path, default=ROOT / "common" / "seeds.json")
    args = ap.parse_args()

    seed_data = json.loads(args.seeds_file.read_text())
    seeds = seed_data["train"][args.start: args.start + args.count]
    if not seeds:
        raise SystemExit("empty seed slice -- check --start/--count against common/seeds.json train length")

    params = load_params(args.params_file)
    print(f"collecting {len(seeds)} episodes (train[{args.start}:{args.start+args.count}]) with params from "
          f"{args.params_file if args.params_file.exists() else 'DEFAULT (no tuned file found)'}")

    obs, act, seed_arr, t_arr, ep_stats = collect(seeds, params, args.max_steps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs, act=act, seed=seed_arr, t=t_arr)

    laps = sum(1 for e in ep_stats if e["lap"])
    rewards = [e["reward"] for e in ep_stats]
    print(f"\nwrote {args.out}: {len(obs)} frames from {len(ep_stats)} episodes")
    print(f"laps completed: {laps}/{len(ep_stats)} ({laps/len(ep_stats)*100:.1f}%)")
    print(f"reward mean={np.mean(rewards):.1f} std={np.std(rewards):.1f}")

    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(ep_stats, indent=2))


if __name__ == "__main__":
    main()
