"""CMA-ES tuning of the privileged expert's control gains.

Only uses FastCarRacing with render=False for every step: the expert reads
raw env/Box2D state directly (no pixels at all), so during tuning we never
need to pay the rendering cost. ~3400 steps/s here vs ~70-115 steps/s with
rendering -> the whole CMA-ES search below (pop=12 x ~30 gens x 6 seeds x
<=1000 steps) finishes in a few minutes instead of hours.

Fitness = mean per-episode reward over the TUNE_SEEDS (a fixed slice of the
"selection" seed set -- tuning gains counts as hyperparameter selection, so
by protocol this must not touch train or test seeds). A second, disjoint
slice (VERIFY_SEEDS) checks the winner doesn't just overfit the tuning
seeds before we accept it.

Run: python expert/tune_expert.py --generations 30 --popsize 12
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import cma

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.fast_car_racing import FastCarRacing  # noqa: E402
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402

PARAM_BOUNDS = {
    "k_heading": (0.5, 6.0),
    "max_steer_rate": (0.1, 2.0),
    "lookahead_base": (2.0, 15.0),
    "lookahead_speed_gain": (0.05, 1.5),
    "v_max": (20.0, 95.0),
    "curve_speed_gain": (2.0, 90.0),
    "brake_lookahead_time": (0.5, 4.0),
    "kp_speed": (0.3, 2.0),
    "kp_brake": (0.1, 1.5),
    "target_speed_down_alpha": (0.1, 0.9),
    "target_speed_up_alpha": (0.02, 0.5),
    "gas_steer_penalty": (0.0, 1.5),
}
KEYS = list(PARAM_BOUNDS.keys())


def decode(x01: np.ndarray) -> ExpertParams:
    x01 = np.clip(x01, 0.0, 1.0)
    kwargs = {}
    for k, v in zip(KEYS, x01):
        lo, hi = PARAM_BOUNDS[k]
        kwargs[k] = float(lo + v * (hi - lo))
    return ExpertParams(**kwargs)


def encode(params: ExpertParams) -> np.ndarray:
    x = []
    for k in KEYS:
        lo, hi = PARAM_BOUNDS[k]
        v = getattr(params, k)
        x.append((v - lo) / (hi - lo))
    return np.array(x)


def episode_reward(env, expert: PurePursuitExpert, params: ExpertParams, seed, max_steps=1000):
    expert.p = params
    obs, info = env.reset(seed=seed)
    expert.reset(env)
    total = 0.0
    step = 0
    for step in range(1, max_steps + 1):
        action = expert.act(env)
        obs, reward, terminated, truncated, info = env.step(action, render=False)
        total += reward
        if terminated or truncated:
            break
    tile_frac = env.tile_visited_count / max(1, len(env.track))
    lap = bool(info.get("lap_finished", False))
    return total, step, tile_frac, lap


def evaluate(params: ExpertParams, seeds, env, expert, max_steps=1000):
    rewards = []
    for seed in seeds:
        r, step, tile_frac, lap = episode_reward(env, expert, params, seed, max_steps)
        rewards.append(r)
    return float(np.mean(rewards))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--tune-n", type=int, default=6)
    ap.add_argument("--verify-n", type=int, default=10)
    ap.add_argument("--sigma0", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=ROOT / "expert" / "best_params.json")
    ap.add_argument("--seed-file", type=Path, default=ROOT / "common" / "seeds.json")
    ap.add_argument("--x0-from-default", action="store_true", default=True)
    args = ap.parse_args()

    seed_data = json.loads(args.seed_file.read_text())
    selection = seed_data["selection"]
    tune_seeds = selection[: args.tune_n]
    verify_seeds = selection[args.tune_n : args.tune_n + args.verify_n]
    print(f"tune_seeds(n={len(tune_seeds)})={tune_seeds}")
    print(f"verify_seeds(n={len(verify_seeds)})={verify_seeds}")

    env = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)
    expert = PurePursuitExpert()

    x0 = encode(ExpertParams())
    es = cma.CMAEvolutionStrategy(x0.tolist(), args.sigma0, {
        "popsize": args.popsize,
        "bounds": [0.0, 1.0],
        "seed": 2026,
        "verbose": -9,
    })

    best_fit = -1e18
    best_params = None
    t0 = time.perf_counter()
    gen = 0
    while gen < args.generations and not es.stop():
        gen += 1
        solutions = es.ask()
        fitnesses = []
        for x in solutions:
            params = decode(np.array(x))
            fit = evaluate(params, tune_seeds, env, expert)
            fitnesses.append(-fit)  # cma minimizes
            if fit > best_fit:
                best_fit = fit
                best_params = params
        es.tell(solutions, fitnesses)
        elapsed = time.perf_counter() - t0
        print(f"gen {gen}/{args.generations} best_so_far={best_fit:.1f} elapsed={elapsed:.1f}s", flush=True)
        # checkpoint every generation so a kill/timeout doesn't lose progress
        args.out.write_text(json.dumps({
            "params": {k: getattr(best_params, k) for k in KEYS},
            "tune_fitness": best_fit,
            "tune_seeds": tune_seeds,
            "verify_seeds": verify_seeds,
            "generations_done": gen,
            "status": "in_progress",
        }, indent=2))

    env.close()

    print("\n=== best on tune seeds:", best_fit, "===")
    print(best_params)

    # verify on a disjoint slice of selection seeds
    env2 = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)
    expert2 = PurePursuitExpert()
    verify_rewards, verify_laps, verify_tiles = [], [], []
    for seed in verify_seeds:
        r, step, tile_frac, lap = episode_reward(env2, expert2, best_params, seed)
        verify_rewards.append(r)
        verify_laps.append(lap)
        verify_tiles.append(tile_frac)
    env2.close()
    print(f"\n=== verify on disjoint selection slice (n={len(verify_seeds)}) ===")
    print(f"reward mean={np.mean(verify_rewards):.1f} std={np.std(verify_rewards):.1f}")
    print(f"laps completed: {np.mean(verify_laps)*100:.1f}%")
    print(f"tile_frac mean={np.mean(verify_tiles):.2f}")

    args.out.write_text(json.dumps({
        "params": {k: getattr(best_params, k) for k in KEYS},
        "tune_fitness": best_fit,
        "tune_seeds": tune_seeds,
        "verify_seeds": verify_seeds,
        "verify_reward_mean": float(np.mean(verify_rewards)),
        "verify_lap_pct": float(np.mean(verify_laps) * 100),
        "status": "done",
    }, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
