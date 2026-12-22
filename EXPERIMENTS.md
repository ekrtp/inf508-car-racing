# EXPERIMENTS.md — what we tried, why, what happened, what we decided

One entry per real experiment/decision. Numbers are always measured, never guessed; seed sets per
`common/seeds.json` (train/selection/test disjoint, 42+123 reserved as "public"/report-only).

## 2026-12-22 — Environment profiling

**What**: measured `gym.make("CarRacing-v3", continuous=True, domain_randomize=False).step()` throughput, and
split it into physics-only vs render-only cost.
**Why**: brief flagged rendering as the likely bottleneck; needed a number before deciding whether a
training-speed hack was worth building.
**Result**: full step ~72 steps/s; physics-only (`car.step`+`world.Step`, no `_render`) ~9100 steps/s;
render-only (`_render("state_pixels")`) ~115 steps/s. Rendering is >95% of wall time. Reward/termination/tile
bookkeeping all come from Box2D's `FrictionDetector` contact listener during `world.Step`, independent of
rendering (confirmed by reading `gymnasium.envs.box2d.car_racing` source).
**Decision**: built `common/fast_car_racing.py`, a `CarRacing` subclass with a `render: bool` flag on `step()`.
Verified bit-identical reward to the real env for an identical action sequence, with and without render-skipping
on arbitrary frames. Used for: the privileged expert's own control loop (zero pixels needed) and will be used for
Agent B's frame-skip RL rollouts. Never used for anything that produces a reported number.

## 2026-12-22 — Privileged expert v1: pure-pursuit, hand-picked gains

**What**: `expert/expert_controller.py` `PurePursuitExpert` — pure-pursuit steering to a speed-scaled lookahead
point on the track centerline (`env.unwrapped.track`), plus a curvature-based target speed.
**Why**: brief's suggested path for Agent A's data-generating expert; also establishes a reference "how good
can privileged driving get" ceiling.
**Result (hand-picked gains, v_max=32, curve_speed_gain=14, first design)**: on 8 selection seeds, mean reward
≈ -20.7 (worse than useless — bang-bang braking on straights). Root cause: curvature estimated as a *sum* over
a small fixed window right after the lookahead point; every time that window's trailing edge crossed a curve
boundary the estimate jumped discontinuously, slamming the brakes transiently even on straight track.
**Decision**: switched to a precomputed, smoothed per-tile curvature array, and target speed = `v_max / (1 +
gain * max(curvature in a braking-distance-scaled horizon))` — MAX not SUM (sum re-introduces the same window-
boundary flicker on long turns), with an asymmetric EMA (react fast to a lower target, slow to a higher one) so
it still brakes early but doesn't yo-yo back to full throttle right after. Also removed an unnecessary manual
steer-rate limiter after finding the steering joint (`car_dynamics.py`) already physically rate-limits to
3 rad/s — our extra limiter was fighting the physics for no benefit. Result after this fix (still hand-picked
gains): mean reward ≈199 on the same 8 seeds, no crashes, but cruise speed on straights stayed far below the
car's actual ~100 units/s top speed (measured separately) — visibly too conservative.

## 2026-12-22 — CMA-ES tuning the expert's gains (found + fixed a real wiring bug)

**What**: `expert/tune_expert.py`, CMA-ES over 12 continuous gains (`PARAM_BOUNDS`), fitness = mean reward over
a fixed 6-seed slice of `selection`. Enabled by the `FastCarRacing(render=False)` speedup: the expert needs zero
pixels, so tuning runs at ~3400 steps/s (controller overhead included) instead of ~70-115 — a ~30-50x speedup
that turns a multi-hour search into ~13 minutes.
**First attempt result**: completely flat fitness across every candidate and every generation (CMA's own
`tolflatfitness` stop criterion fired immediately). Looked like a landscape/saturation problem at first (plausible
given how many of the controller's outputs are hard-clipped to [0,1]/[-1,1]) — spent time disabling CMA's stop
criteria and forcing it to keep sampling, which (correctly) kept producing the same number.
**Root cause**: a genuine bug, not the physics — `evaluate()`/`episode_reward()` constructed the `PurePursuitExpert`
once with default params and never applied each candidate's sampled `params` to it before running the episode.
Every individual in every generation was silently evaluating the *same* default config. The same bug existed
independently in a manual parameter-sweep script written just before this (same symptom: 5 very different
`v_max`/`curve_speed_gain` combos gave the exact same reward to one decimal place — that repetition was the
actual tell, not the CMA stop flag).
**Fix**: set `expert.p = params` at the top of every episode evaluation. Re-ran: reward on the 6 tune seeds
climbed from ~470 (generation 1) to ~918 by generation ~28 (gym's own "solved" bar is mean reward >900 over 100
episodes) and kept creeping up through generation 40.
**Lesson**: when a black-box optimizer reports flat/degenerate fitness across genuinely different candidates,
suspect the objective function isn't using the candidate at all before reaching for optimizer-level fixes
(disabling stop criteria, raising sigma, etc.). A quick "run 2-3 wildly different configs by hand and diff the
results" check would have caught this in under a minute instead of after a full wasted CMA run.
**Status**: tuning finished. Final: CMA best on 6 tune seeds = 925.7. Verify on a disjoint 10-seed selection
slice: reward mean=922.6 std=8.1, **100% laps completed**, tile_frac mean=1.00 — comfortably over gym's own
"solved" bar (mean reward >900/100ep) and above every published baseline the brief lists (PPO 873.8±48, DQN
872.5±134, SAC 787.7±120, World Models 906±21/915.9). Cross-checked under the REAL rendered env (not just the
render-skipped training env) on a further-disjoint 20-seed slice: 10/11 episodes completed laps before the
check script timed out (reward ~910-930, frames 694-873 per completed lap), one outright failure (seed
862526022: reward 146.2, tile_frac 0.25, got stuck without crashing, ran out of the 1000-step budget) — roughly
a 90% single-track success rate on this quick sample, consistent with the FastCarRacing verify number within
noise. Accepted as the expert for phase-2 data collection; the occasional hard-track failure is expected for a
v1 controller and is fine to carry into the BC data (DAgger rounds will show whether the student CNN needs to be
more robust than its teacher, or whether the hard tracks need a second expert pass with different gains).

Final tuned params are in `expert/best_params.json` (`"status": "done"`). Key values: `v_max=93.3` (vs the
hand-picked v1 guess of 32 — confirms the hand tuning was leaving most of the car's ~100 units/s top speed on
the table), `curve_speed_gain=3.09` (much gentler cornering slowdown than hand-picked 14 — CMA found that with
a *properly shaped* braking-distance horizon, the car can carry much more speed through corners than the naive
guess assumed), `brake_lookahead_time=0.54s` (brakes later/harder than the 2.6s hand guess, consistent with the
higher achievable speeds), `max_steer_rate=0.28` (tighter than removing the limiter entirely — some rate
limiting does help after all, just much less than the original 0.55 guess).

## Open questions / not yet decided
- Whether 1000-step full-lap completion is achievable at all on the hardest generated tracks with pure-pursuit +
  centerline tracking, or whether a proper minimum-curvature racing line (lateral offset, not just centerline)
  is needed to hit the lexicographic "finish every lap, fewest frames" target reliably. Revisit once we have
  verify-slice lap-completion % from the tuned expert; if it's low, this is the next lever before spending more
  CMA budget on the same control law.
- Box2D 2.3.5 vs the 2.3.10 wheel used here: not yet cross-checked. Student README names 2.3.5 specifically.
  TODO before freezing: run both agents once under a 2.3.5 build (conda-forge/micromamba route) to confirm no
  behavior drift, per the task's "different Box2D build must not break the agent" robustness requirement.
