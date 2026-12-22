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
- Box2D 2.3.5 vs the 2.3.10 wheel used here: not yet cross-checked. Student README names 2.3.5 specifically.
  TODO before freezing: run both agents once under a 2.3.5 build (conda-forge/micromamba route) to confirm no
  behavior drift, per the task's "different Box2D build must not break the agent" robustness requirement.
- DAgger round 2+: bc_v2 (90% laps) still has 2/20 failures on the selection eval; a second DAgger round
  (rollout bc_v2, relabel with expert, retrain) is the natural next lever if Agent A needs to go higher before
  the freeze deadline.

## 2026-12-22 (session 2) — Fast renderer for training observations (culling, not approximation)

**What**: `common/fast_render.py` `FastRenderCarRacing`. Profiled `_render()` first (see table below) instead of
guessing. Full render = 13.5 ms, split: `Surface()` reallocation 1.16 ms, **`_render_road` 8.35 ms (62%,
dominant)**, `smoothscale` (1000x800→96x96) 1.91 ms, `Font()` reconstruction 0.43 ms, car+indicators 0.22 ms.
`_render_road` is expensive because it iterates a hardcoded 20x20=400-patch grass checkerboard plus every road
tile EVERY frame regardless of what's actually visible in the 1000x800 window — `_draw_colored_polygon` already
has an on-screen bounds check, but only AFTER transforming every corner of every one of ~400+600 shapes in a
Python loop, every frame.
**Why**: brief/owner flagged this as the single largest remaining lever for training throughput (vs the
render-SKIP trick in `common/fast_car_racing.py`, which only helps on frame-skip's throwaway frames).
**Approach**: do the same "on-screen?" test numpy-vectorized over ALL grass patches / road tile centers at once,
BEFORE the per-polygon Python loop, using a generous (safety-margined) world-space circular radius around the
car derived from the window's half-diagonal / current zoom (same guarantee the original per-shape MAX_SHAPE_DIM
margin gives, just computed once for everything instead of per-shape). Shapes outside the radius provably can't
touch the visible window, so they're skipped before ever reaching `_draw_colored_polygon` — this is pure culling
of provably-invisible work, not a resolution/quality approximation, so the target was zero pixel difference, not
"small". Also: cache the big-reward `Font()` object (was rebuilt from the font file every frame) and reuse the
window `Surface` object across frames instead of reallocating it.
**Bugs found and fixed before it was pixel-exact** (both only showed up in the multi-episode benchmark, not a
single-seed smoke test — lesson: always validate a caching optimization across an episode BOUNDARY, not just
within one episode):
1. Road-tile-center cache invalidated by `len(self._road_centers) != len(self.road_poly)` — two different
   randomly generated tracks can have the same tile count by coincidence, so after a `reset()` the cache could
   silently stay stale, culling against the PREVIOUS track's geometry. Fixed by invalidating on object identity
   (`self.road_poly is self._road_poly_ref`) instead of length.
2. The reused persistent `Surface` was never cleared. `pygame.Surface()` is black by default; the field/background
   polygon only covers the FULL window once zoomed in enough (roughly after the first second — at low zoom the
   PLAYFIELD square maps to fewer pixels than the window, leaving the margins unpainted by any draw call). The
   real env gets black margins "for free" from a fresh `Surface()` every frame; our reused buffer leaked the
   PREVIOUS frame's (or previous episode's) pixels into those margins during every episode's zoom-in. Fixed with
   an explicit `.fill((0,0,0))` on the reused buffer every frame (measured ~0.30 ms — far cheaper than the 1.16 ms
   reallocation it replaces, and restores the "guaranteed black if unpainted" invariant the real env has for free).
**Validation** (`common/bench_fast_render.py`, run on 8 TRAIN seeds never used for anything else, 60 steps/seed,
covering the first-second zoom-in and the indicator bar explicitly): **max pixel diff = 0/255, mean diff =
0.0 over 488 compared frames** — truly pixel-identical, not just close. Closed-loop check with a pixel-reading
policy (the placeholder heuristic) on 5 of those seeds: identical actions every step (`atol=1e-6`), identical
cumulative reward to 4 decimal places, on all 5. **Both acceptance criteria met decisively — accepted.**
**Speed-up measured**: full-step throughput 74.5 steps/s (real) → 136.1 steps/s (fast), **1.83x**, from a
single rendered frame. Combined with the existing render-skip mechanism (`common/fast_car_racing.py`) at
frame-skip=4 for RL rollouts: 561.3 physics-steps/s vs the original 72 steps/s baseline with no tricks at all —
**~7.8x** combined training-throughput speedup. Never used for reported numbers; final evaluation is always the
totally unmodified `gym.make(...)`.
## 2026-12-22 (session 2) — PPO action-repeat: a cheap expert-based proxy before spending training budget

**What**: before committing the overnight PPO run to an action-repeat value, ran the TUNED EXPERT (not a
learned policy) holding its own chosen action for `k` consecutive physics steps, `k` in {1,2,4,6,8,12}, on a
10-seed slice of `selection` disjoint from the slice used to tune the expert's own gains. Zero training cost
(uses `FastCarRacing(render=False)`, the expert needs no pixels either way), a few seconds total.
**Why**: the brief asks for "action repeat tuned on selection seeds" for Agent B; a full PPO training-curve
comparison per candidate value is expensive (hours each), and this track's required control bandwidth is a
property of the TRACK/PHYSICS, not of which controller is driving — a sharp, strong controller forced to act
coarsely is a reasonable (if imperfect) lower-bound signal for how coarse ANY controller, including a learned
one, can safely be.
**Result**:
```
action_repeat= 1: reward mean=843.7 std=232.5 laps=90.0% mean_frames=810
action_repeat= 2: reward mean=842.2 std=236.0 laps=90.0% mean_frames=812
action_repeat= 4: reward mean= 21.9 std= 23.3 laps= 0.0% mean_frames=1000
action_repeat= 6: reward mean= -0.4 std= 13.4 laps= 0.0% mean_frames=1000
action_repeat= 8: reward mean= -3.8 std=  6.7 laps= 0.0% mean_frames=1000
action_repeat=12: reward mean= -4.1 std=  8.5 laps= 0.0% mean_frames=1000
```
Performance is flat from 1→2, then collapses completely (laps 90%→0%, reward 843→22) at 4 and stays near-zero
beyond that. This track needs steering corrections at least every ~2 frames through its sharper corners; holding
an action for 4+ frames drives the car off the road outright, repeatedly, regardless of how good the
instantaneous action was when the hold started.
**Decision**: default `--action-repeat 2` for PPO (changed from an initial literature-default guess of 4, which
this experiment shows would have likely crippled training on THIS set of tracks before a single gradient step).
Halves render calls relative to no skip, while the cheap proxy shows ~zero quality cost. Caveat recorded
explicitly: this is an EXPERT-driving proxy, not a PPO result — a learned policy could in principle do better
than literal action-holding by learning to output a smoothed/anticipatory action over the hold window, so this
should be revisited if PPO's own learning curve plateaus oddly; it is a sensible prior, not a proof.

**Lesson reinforced** (same shape as the CMA-ES bug from session 1): a caching/reuse optimization's blast radius
is "does it still produce EXACTLY the same output," and the cheapest way to find out is a byte-for-byte
multi-episode comparison script, not spot-checking a few frames within one rollout.

## 2026-12-22 (session 2) — Agent A: plain BC vs one DAgger round (measured, not assumed)

**What**: trained `SmallCNN` (grayscale 4-frame stack, tanh/sigmoid heads) by behavior cloning on the 300
expert episodes (233,062 frames) collected in session 1 — `bc_v1`, 30 epochs, Adam+MSE. Evaluated on 20
`selection` seeds via the real unmodified env (`common/eval_harness.py`). Then ran one DAgger round:
`agents/agent_A_imitation/dagger_collect.py` rolled out `bc_v1`'s OWN policy on 100 fresh `train` episodes
(seeds 300-400, i.e. disjoint from the original 300 used for BC), and at every visited state queried the
(non-acting) expert for what it would have done there — 82,215 relabeled frames. Retrained from scratch on
BC+DAgger combined (315,277 frames) for 15 epochs — `bc_v2`. Re-evaluated on the SAME 20 selection seeds.
**Why**: per the owner's explicit instruction, plain BC is expected to drift off-distribution and should be
judged only after at least one DAgger round, not taken as Agent A's real number.
**Result** (same 20 `selection` seeds both times, real unmodified env):
| | reward mean | reward std | laps completed | mean frames/completed lap | failures (off-track) |
|---|---|---|---|---|---|
| heuristic baseline (session 1) | 227.7 | 157.6 | 0% (0/20 on a 10-seed subset) | n/a | 4/10 |
| **bc_v1 (plain BC)** | 695.2 | 283.4 | **55% (11/20)** | 711.1 | 0 |
| **bc_v2 (BC + 1 DAgger round)** | **875.0** | 167.6 | **90% (18/20)** | 764.4 | 0 |
| expert (privileged, NOT comparable) | 922.6 | 8.1 | 100% | ~768 | 0 |
| published PPO (BRIEF.md, 1M steps) | 873.8 | 48 | — | — | — |
| published DQN | 872.5 | 134 | — | — | — |
| published SAC | 787.7 | 120 | — | — | — |

One DAgger round alone (not even a full loop of several rounds) moved Agent A from "nails it half the time,
times out the other half" (0 outright crashes either way — the failure mode is running out of the 1000-step
budget mid-track, not driving off-road) to 90% lap completion and a reward mean that now edges past the
published DQN and SAC numbers and is within noise of published PPO. predict() cost ~1.4-1.5 ms/call on CPU
(1 thread) both times — negligible, well within any reasonable inference budget.
**Decision**: `bc_v2` wired into `submission/Group_XX/Imitation_CNN/` (passes `validate.py`). A second DAgger
round is the clear next lever (2/20 failures remain) if there's time before the freeze deadline; logged as an
open question above rather than assumed to be worth it without measuring.
**Note on the whole run**: Agent A's BC/DAgger training ran on a mix of CPU and GPU this session — see the
next entry, since switching devices mid-run produced a real, measured, counter-intuitive finding about where
this particular workload's bottleneck actually is.

## 2026-12-22 (session 2) — CPU vs GPU for Agent A's BC training: GPU didn't help (measured)

**What**: `bc_v1` started on CPU (GPU was saturated by the recap-video job: 150-460 MiB free, 93-99% util,
checked via `nvidia-smi` every time before touching it). Epochs 1-4 on CPU: 157-314s each (noisy, likely
other processes on the shared box). Partway through, the recap job's GPU phase apparently finished (freed to
3.3+ GB, ~25% util) — killed the CPU job cleanly (checkpointed every epoch, zero progress lost) and resumed
with `--device cuda`. Epoch 5 (first GPU epoch, includes CUDA context/kernel warmup): 253.3s — barely
different from the CPU epochs. Epochs 6+: settled to ~33-47s, clearly faster, but NOT dramatically so for how
small this model is.
**Why this matters**: don't assume "GPU = faster" without checking where the actual bottleneck is. This
dataset's `__getitem__` does per-sample uint8→float conversion and frame-stack windowing in pure Python
(`num_workers=0`), which for a 3-conv-layer CNN this small is plausibly comparable in cost to the forward/
backward pass itself — moving the matmuls to GPU doesn't help a data-loading-bound pipeline, and the extra
CPU<->GPU transfer per batch can even cost MORE than it saves until something else (OS disk cache warming up,
whatever freed mid-run) tips the balance. The eventual ~35-45s/epoch on GPU IS faster than CPU's ~157-314s,
just nowhere near the naive "CNNs are way faster on GPU" expectation, and the first GPU epoch was flatly not
faster at all.
**Decision/lesson**: for Agent A's future DAgger rounds (bigger combined datasets), raise `--num-workers` for
the DataLoader (parallel data loading) if training time becomes a real bottleneck, rather than just assuming
`--device cuda` fixes it — mind the 3-worker budget if doing so. Don't trust a single epoch's timing right
after switching devices (CUDA warmup inflates it); look at 2-3 epochs before concluding anything about speed.

## 2026-12-22 (session 2) — PPO (Agent B) overnight launch: measured throughput before committing a budget

**What**: before picking `--total-steps` for the overnight run, measured actual throughput with the real
launch configuration (`--num-envs 3 --action-repeat 2 --rollout-steps 256`, `AsyncVectorEnv` = 3 real
subprocesses) for 15,360 steps. Steady-state (excluding one-time subprocess-startup overhead in the first
update): ~201.6 steps/s. Then launched the real run with `--rollout-steps 512` (halves relative per-update
subprocess/bookkeeping overhead): measured ~7.5-8.2s/update at `steps_per_update = 512*3 = 1536`, i.e.
~187-205 steps/s, consistent with the smaller-rollout measurement.
**Why**: "leave a long resumable run going overnight" is only honest if the ETA is measured, not guessed —
especially since `total_steps` is just an upper bound the resumable loop runs toward (increasing it on a later
resume costs nothing, so there's no harm picking generously once throughput is known).
**Decision**: `--total-steps 5,000,000` (≈3255 updates at `steps_per_update=1536`) ≈ **~6.9 hours** at the
measured ~201 steps/s, checkpointed every update (`runs/agent_B_ppo/ppo_v1/ckpt.pt`), `metrics.csv` has the
learning-curve data (update, global_step, wall_time, policy_loss, value_loss, entropy, train/eval reward).
`--eval-every 100 --eval-episodes 5` keeps periodic-eval overhead to roughly 10-20% of wall time rather than
dominating it (an eval episode costs ~15-17s real-env wall time; evaluating every single update would have
multiplied total wall time several-fold for no benefit this early in training). GPU headroom checked before
launch (3.2 GB free, above the 2.5 GB floor) and monitored stable at ~2.6 GB free / 18-29% util through the
first dozen updates — no sign of contention with whatever else is on the card tonight.

## Agent B: ppo_v1 stopped, ppo_v2 started (2026-12-22, 20:48)

ppo_v1 was stopped after about 100k decisions. Its training reward (-20) was no better than an untrained policy (-26).
Code review found these problems; all are fixed in ppo_v2:

1. Separate gas and brake outputs both start near 0.5 and the brake wins: mean speed 4 (12 train seeds, untrained policy).
   One pedal axis (brake below 0.3, gas above): mean speed 19.
2. The critic was given the privileged state AFTER the action, so the baseline depended on the action.
3. All three envs used the same random seed and drove the same tracks in the same order.
4. No reward scaling, and actor and critic gradients were clipped together, so a large value loss shrank the actor's step.
5. Gymnasium's default NEXT_STEP autoreset adds one fake transition per episode; now SAME_STEP.
6. Stuck cars drove on until frame 1000. Training episodes now end after 150 frames without a new tile (penalty -20, equal
   to the discounted cost of standing still). Evaluation is not shortened.
7. agent_template.py advanced the frame stack every frame, training only every second frame. Now identical: the template on
   the real env reproduces the training-side evaluation exactly (2 seeds, action difference 0).

Same number of decisions (98k): ppo_v1 reward -20, ppo_v2 +647 (training episodes, sampled actions). Several things changed at
once, so this does not show how much each fix contributes. Curve of the stopped run: results/training_curves/ppo_v1_aborted.csv.
