"""Evaluation harness: load a submission-style Agent folder and run it on a
named seed set from common/seeds.json, with the UNMODIFIED gymnasium env
(never FastCarRacing -- that's training-only). Writes one row per episode to
a CSV and prints aggregate stats.

Usage:
    python common/eval_harness.py --agent path/to/PPO_Beta \
        --seeds selection --episodes 20 --out results/ppo_beta_selection.csv

Seed set names: public | train | selection | test (see common/seeds.json).
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GYM_VERSION = "1.2.2"


def load_agent(folder: Path):
    folder = Path(folder).resolve()
    for name in ("agent.py",):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {folder / name}")
    sys.path.insert(0, str(folder))
    old_cwd = os.getcwd()
    os.chdir(folder)
    spec = importlib.util.spec_from_file_location("student_agent", folder / "agent.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    agent = module.Agent()
    os.chdir(old_cwd)
    for method in ("reset", "predict"):
        if not callable(getattr(agent, method, None)):
            raise TypeError(f"Agent.{method} must be callable")
    return agent


def make_env():
    import gymnasium as gym
    if gym.__version__ != GYM_VERSION:
        raise RuntimeError(f"Expected Gymnasium {GYM_VERSION}; found {gym.__version__}")
    return gym.make("CarRacing-v3", continuous=True, domain_randomize=False)


def run_episode(agent, env, seed: int, max_steps: int):
    obs, _ = env.reset(seed=seed)
    agent.reset(seed)
    total = 0.0
    predict_times = []
    terminated = truncated = False
    lap_finished = False
    step = 0
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        action = np.asarray(agent.predict(obs), dtype=np.float32)
        predict_times.append(time.perf_counter() - t0)
        if not env.action_space.contains(action):  # as strict as validate.py; Box2D accepts nan silently
            raise ValueError(f"invalid action {action!r}, seed {seed}, frame {step}")
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        if terminated or truncated:
            lap_finished = bool(info.get("lap_finished", False))
            break
    tile_frac = None
    try:
        tile_frac = env.unwrapped.tile_visited_count / max(1, len(env.unwrapped.track))
    except Exception:
        pass
    return {
        "seed": seed,
        "reward": total,
        "frames": step,
        "lap_finished": lap_finished,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "tile_frac": tile_frac,
        "predict_ms_mean": float(np.mean(predict_times)) * 1000.0,
        "predict_ms_p95": float(np.percentile(predict_times, 95)) * 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True, help="folder with agent.py")
    ap.add_argument("--seeds", choices=["public", "train", "selection", "test", "selection2", "test2"], required=True)
    ap.add_argument("--episodes", type=int, default=None, help="limit episode count (default: all in set)")
    ap.add_argument("--start", type=int, default=0, help="offset into the seed set")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-file", type=Path, default=ROOT / "common" / "seeds.json")
    args = ap.parse_args()

    seed_data = json.loads(args.seeds_file.read_text())
    seed_list = seed_data[args.seeds][args.start:]
    if args.episodes is not None:
        seed_list = seed_list[: args.episodes]

    agent = load_agent(args.agent)
    env = make_env()
    rows = []
    try:
        for i, seed in enumerate(seed_list):
            row = run_episode(agent, env, seed, args.max_steps)
            rows.append(row)
            print(
                f"[{i+1}/{len(seed_list)}] seed={seed} reward={row['reward']:.1f} "
                f"frames={row['frames']} lap={row['lap_finished']} "
                f"predict_ms={row['predict_ms_mean']:.2f}"
            )
    finally:
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rewards = np.array([r["reward"] for r in rows])
    laps = np.array([r["lap_finished"] for r in rows])
    completed_frames = np.array([r["frames"] for r in rows if r["lap_finished"]])
    predict_ms = np.array([r["predict_ms_mean"] for r in rows])
    print("\n=== aggregate:", args.agent, "on", args.seeds, f"(n={len(rows)}) ===")
    print(f"reward: mean={rewards.mean():.2f} std={rewards.std():.2f} median={np.median(rewards):.2f} "
          f"min={rewards.min():.2f} p5={np.percentile(rewards, 5):.2f}")
    print(f"laps completed: {laps.mean()*100:.1f}% ({laps.sum()}/{len(laps)})")
    if len(completed_frames):
        print(f"mean frames per completed lap: {completed_frames.mean():.1f}")
    else:
        print("mean frames per completed lap: n/a (0 laps completed)")
    print(f"failures (terminated off-track before step limit, no lap): "
          f"{sum(1 for r in rows if r['terminated'] and not r['lap_finished'])}")
    print(f"predict() ms/call: mean={predict_ms.mean():.3f} max={predict_ms.max():.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
