"""Validates common/fast_render.py against the real env before it's trusted
for any training job: (a) speedup, (b) per-frame pixel difference over many
frames on TRAIN seeds (including the first-second zoom-in and the indicator
bar), and (c) closed-loop policy-consistency -- a pixel-reading policy must
choose the exact same actions (hence get the exact same reward) on both.

Acceptance rule (per the owner's instruction): accept the fast renderer only
if the pixel difference is small AND a policy scores identically on real vs
fast observations. Otherwise keep the real renderer for training too (it'd
just mean fewer env steps/sec during Agent B's rollouts).

Usage: python common/bench_fast_render.py --n-seeds 8 --steps-per-seed 60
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
from common.fast_render import FastRenderCarRacing  # noqa: E402


def open_loop_pixel_diff(seeds, steps_per_seed, action_fn):
    """Same action sequence (open loop, action depends only on step index /
    car state read identically from both envs -- NOT on pixels, so both envs
    see the exact same actions regardless of any rendering difference) fed
    to both envs; compares observations frame by frame."""
    real_env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    fast_env = FastRenderCarRacing(render_mode=None, continuous=True, domain_randomize=False)

    max_diffs, mean_diffs = [], []
    per_frame_records = []
    for seed in seeds:
        obs_r, _ = real_env.reset(seed=seed)
        obs_f, _ = fast_env.reset(seed=seed)
        # frame 0 (post-reset, pre-step) comparison too -- covers the very
        # first zoom-in frame.
        d = np.abs(obs_r.astype(np.int16) - obs_f.astype(np.int16))
        max_diffs.append(int(d.max())); mean_diffs.append(float(d.mean()))
        per_frame_records.append((seed, 0, int(d.max()), float(d.mean())))

        for t in range(1, steps_per_seed + 1):
            action = action_fn(t)
            obs_r, r_r, term_r, trunc_r, info_r = real_env.step(action)
            obs_f, r_f, term_f, trunc_f, info_f = fast_env.step(action, render=True)
            d = np.abs(obs_r.astype(np.int16) - obs_f.astype(np.int16))
            max_diffs.append(int(d.max())); mean_diffs.append(float(d.mean()))
            per_frame_records.append((seed, t, int(d.max()), float(d.mean())))
            assert abs(r_r - r_f) < 1e-9, f"reward mismatch seed={seed} t={t}: {r_r} vs {r_f}"
            if term_r or trunc_r or term_f or trunc_f:
                break
    real_env.close()
    fast_env.close()
    return max_diffs, mean_diffs, per_frame_records


def speed_benchmark(seed, steps, action_fn):
    real_env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    obs, _ = real_env.reset(seed=seed)
    t0 = time.perf_counter()
    for t in range(1, steps + 1):
        obs, r, term, trunc, info = real_env.step(action_fn(t))
        if term or trunc:
            obs, _ = real_env.reset(seed=seed)
    dt_real = time.perf_counter() - t0
    real_env.close()

    fast_env = FastRenderCarRacing(render_mode=None, continuous=True, domain_randomize=False)
    obs, _ = fast_env.reset(seed=seed)
    t0 = time.perf_counter()
    for t in range(1, steps + 1):
        obs, r, term, trunc, info = fast_env.step(action_fn(t), render=True)
        if term or trunc:
            obs, _ = fast_env.reset(seed=seed)
    dt_fast = time.perf_counter() - t0
    fast_env.close()
    return dt_real, dt_fast


def policy_consistency_check(seeds, max_steps=400):
    """Closed-loop: a pixel-reading heuristic policy must pick identical
    actions (hence get identical reward) on both envs, since the observations
    must be identical for that to happen -- the strongest form of the
    'policy scores the same' acceptance criterion."""
    sys.path.insert(0, str(ROOT / "submission" / "Group_XX" / "Imitation_CNN"))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "heuristic_agent", ROOT / "submission" / "Group_XX" / "Imitation_CNN" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    results = []
    for seed in seeds:
        real_env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
        fast_env = FastRenderCarRacing(render_mode=None, continuous=True, domain_randomize=False)
        agent_r = module.Agent()
        agent_f = module.Agent()
        agent_r.reset(seed)
        agent_f.reset(seed)
        obs_r, _ = real_env.reset(seed=seed)
        obs_f, _ = fast_env.reset(seed=seed)
        total_r = total_f = 0.0
        step = 0
        for step in range(1, max_steps + 1):
            a_r = np.asarray(agent_r.predict(obs_r), dtype=np.float32)
            a_f = np.asarray(agent_f.predict(obs_f), dtype=np.float32)
            assert np.allclose(a_r, a_f, atol=1e-6), f"action mismatch seed={seed} step={step}: {a_r} vs {a_f}"
            obs_r, r_r, term_r, trunc_r, _ = real_env.step(a_r)
            obs_f, r_f, term_f, trunc_f, _ = fast_env.step(a_f, render=True)
            total_r += r_r
            total_f += r_f
            if term_r or trunc_r or term_f or trunc_f:
                break
        real_env.close()
        fast_env.close()
        results.append((seed, step, total_r, total_f))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--steps-per-seed", type=int, default=60)
    ap.add_argument("--speed-steps", type=int, default=600)
    ap.add_argument("--seeds-file", type=Path, default=ROOT / "common" / "seeds.json")
    args = ap.parse_args()

    seed_data = json.loads(args.seeds_file.read_text())
    train_seeds = seed_data["train"][: args.n_seeds]
    print(f"using TRAIN seeds (never selection/test): {train_seeds}")

    # Action sequence crosses the first-second zoom-in and includes varying
    # steer/gas/brake so different code paths in _render (car.draw rotation,
    # indicator bars moving, grass/road at different zooms) all get exercised.
    rng = np.random.default_rng(0)

    def action_fn(t):
        phase = t * 0.05
        steer = 0.5 * np.sin(phase)
        gas = 0.4 + 0.3 * np.sin(phase * 0.37)
        brake = 0.0 if t % 23 else 0.3
        return np.array([steer, max(0.0, gas), brake], dtype=np.float32)

    print("\n=== pixel-difference check (open loop, identical actions) ===")
    max_diffs, mean_diffs, records = open_loop_pixel_diff(train_seeds, args.steps_per_seed, action_fn)
    max_diffs = np.array(max_diffs); mean_diffs = np.array(mean_diffs)
    print(f"frames compared: {len(max_diffs)} (includes frame 0 = post-reset zoom-in start, per seed)")
    print(f"max abs pixel diff over all frames: {max_diffs.max()} / 255")
    print(f"mean abs pixel diff over all frames: {mean_diffs.mean():.6f} / 255")
    nonzero = [(s, t, md, mn) for s, t, md, mn in records if md > 0]
    print(f"frames with ANY nonzero diff: {len(nonzero)} / {len(records)}")
    if nonzero:
        print("worst 5 by max-diff:", sorted(nonzero, key=lambda r: -r[2])[:5])

    print("\n=== speed benchmark ===")
    dt_real, dt_fast = speed_benchmark(train_seeds[0], args.speed_steps, action_fn)
    print(f"real env:  {args.speed_steps/dt_real:.1f} steps/s ({dt_real/args.speed_steps*1000:.2f} ms/step)")
    print(f"fast env:  {args.speed_steps/dt_fast:.1f} steps/s ({dt_fast/args.speed_steps*1000:.2f} ms/step)")
    print(f"speedup: {dt_real/dt_fast:.2f}x")

    print("\n=== closed-loop policy-consistency check (pixel-reading heuristic) ===")
    results = policy_consistency_check(train_seeds[:5])
    for seed, step, r_r, r_f in results:
        print(f"seed={seed} steps={step} reward_real={r_r:.4f} reward_fast={r_f:.4f} "
              f"match={abs(r_r-r_f)<1e-6}")
    all_match = all(abs(r_r - r_f) < 1e-6 for _, _, r_r, r_f in results)

    print("\n=== VERDICT ===")
    accept = (max_diffs.max() == 0) and all_match
    print(f"pixel-identical: {max_diffs.max() == 0}, policy-consistent: {all_match}")
    print("ACCEPT fast renderer for training" if accept else "REJECT -- keep the real renderer for training")


if __name__ == "__main__":
    main()
