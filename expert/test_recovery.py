"""Checks whether the privileged expert can recover from an artificially
induced skid/spin state BEFORE spending collection time generating
perturbation-augmented DAgger data from it (per the owner: "if it does not
[recover], its labels there are useless").

Protocol per trial: drive with the expert normally until it's genuinely
mid-corner (own steer command large AND the car is physically rotating, not
just anticipating via pure-pursuit lookahead) and fast -- that's exactly the
condition under which bc_v2's two real failures happened. Override the
action for a short burst (straight + full throttle, no brake -- "failed to
turn", the actual mechanism behind both real failures) WITHOUT letting the
expert choose during the burst, confirm this produces a genuine excursion
(>=2 wheels leave the road), then hand control BACK to the expert for the
REST of the episode (not just a short recovery window) and check whether
the episode still ends with a completed lap. That is the metric that
actually matters -- not a frame-by-frame "all 4 wheels exactly on a tile"
snapshot, which turned out to be noisy/overly strict near corners even
under normal driving.

Uses FastCarRacing(render=False) -- privileged-state-only physics testing.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.fast_car_racing import FastCarRacing  # noqa: E402
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402


def run_trial(env, expert, seed, burst_len, post_burst_budget=900,
              corner_steer_threshold=0.8, min_ang_vel=1.0, min_speed=30.0, max_warmup_search=900):
    obs, info = env.reset(seed=seed)
    expert.reset(env)
    n_track = len(env.track)

    found_corner = False
    for step in range(1, max_warmup_search + 1):
        a = expert.act(env)
        speed = float(np.linalg.norm(env.car.hull.linearVelocity))
        ang_vel = abs(float(env.car.hull.angularVelocity))
        if abs(a[0]) >= corner_steer_threshold and ang_vel >= min_ang_vel and speed >= min_speed:
            found_corner = True
            break
        obs, r, term, trunc, info = env.step(a, render=False)
        if term or trunc:
            return None
    if not found_corner:
        return None

    tile_at_burst_start = env.tile_visited_count
    burst_action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for _ in range(burst_len):
        obs, r, term, trunc, info = env.step(burst_action, render=False)
        if term or trunc:
            return dict(outcome="crashed_during_burst", tile_frac_final=env.tile_visited_count / n_track)

    grass_post_burst = sum(1 for w in env.car.wheels if len(w.tiles) == 0)
    if grass_post_burst < 2:
        return None  # burst wasn't severe enough to produce a real excursion, discard this trial

    # hand back to the expert for an INDEPENDENT, generous post-burst budget (not
    # bounded by the overall 1000-step episode limit minus however long the corner
    # search took) -- isolates "can the expert recover at all" from "does recovery
    # plus however much of the lap was already driven fit the shared step budget".
    lap_finished = False
    total_reward = 0.0
    tiles_at_start_of_window = env.tile_visited_count
    for _ in range(post_burst_budget):
        a = expert.act(env)
        obs, r, term, trunc, info = env.step(a, render=False)
        total_reward += r
        if info.get("lap_finished"):
            lap_finished = True
        if term or trunc:
            break

    return dict(
        outcome="lap_finished" if lap_finished else "lap_not_finished",
        grass_post_burst=grass_post_burst,
        tile_frac_at_burst=tile_at_burst_start / n_track,
        tile_frac_final=env.tile_visited_count / n_track,
        tiles_gained_post_burst=env.tile_visited_count - tiles_at_start_of_window,
        total_reward=total_reward,
    )


def main():
    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    trial_seeds = seed_data["train"][900:960]

    best = json.loads((ROOT / "expert" / "best_params.json").read_text())
    params = ExpertParams(**best["params"])

    env = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)
    expert = PurePursuitExpert(params)

    results = []
    t0 = time.perf_counter()
    for seed in trial_seeds:
        for burst_len in (13, 15, 17, 18, 20, 25):
            res = run_trial(env, expert, seed, burst_len=burst_len)
            if res is None:
                continue
            res.update(seed=seed, burst_len=burst_len)
            results.append(res)
            print(f"seed={seed} burst={burst_len} -> {res['outcome']} "
                  f"grass_post_burst={res.get('grass_post_burst')} "
                  f"tile_frac: {res.get('tile_frac_at_burst', 0):.2f}->{res.get('tile_frac_final', 0):.2f} "
                  f"reward={res.get('total_reward', float('nan')):.1f}")
    env.close()

    dt = time.perf_counter() - t0
    print(f"\n{len(results)} valid (severe-enough) trials in {dt:.1f}s")
    n_finished = sum(1 for r in results if r["outcome"] == "lap_finished")
    print(f"expert finishes the lap after a severe mid-corner excursion: {n_finished}/{len(results)} "
          f"({n_finished/max(len(results),1)*100:.0f}%)")
    rewards = [r["total_reward"] for r in results if "total_reward" in r]
    if rewards:
        print(f"total_reward (full episode, post-burst): mean={np.mean(rewards):.1f} "
              f"median={np.median(rewards):.1f} min={np.min(rewards):.1f}")
    print("\nbreakdown by burst_len:")
    for bl in sorted(set(r["burst_len"] for r in results)):
        sub = [r for r in results if r["burst_len"] == bl]
        fin = sum(1 for r in sub if r["outcome"] == "lap_finished")
        print(f"  burst_len={bl}: n={len(sub)} finished={fin} ({fin/len(sub)*100:.0f}%) "
              f"mean_reward={np.mean([r['total_reward'] for r in sub]):.1f}")

    out = ROOT / "results" / "expert_recovery_test.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
