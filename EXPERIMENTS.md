# EXPERIMENTS.md — what we tried, why, what happened, what we decided

One entry per real experiment/decision. Numbers are always measured, never guessed; seed sets per
`common/seeds.json` (train/selection/test disjoint, 42+123 reserved as "public"/report-only).

Working notes were removed from the git history on 2026-12-27, which changed all commit numbers. The freeze commits recorded in
`results/test100_freeze.json` (63cf9dc) and `results/round2/test2_freeze.json` (3b3feaa) are now fa2afe4 and 9354e5c.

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
**Status**: tuning finished. Final: CMA best on 6 tune seeds = 925.7. Verify on 10 more selection seeds:
reward mean=922.6 std=8.1, **100% laps completed** on THESE 16 selection seeds — comfortably over gym's own
"solved" bar (mean reward >900/100ep) and above every published baseline the brief lists (PPO 873.8±48, DQN
872.5±134, SAC 787.7±120, World Models 906±21/915.9). Cross-checked under the REAL rendered env (not just the
render-skipped training env) on a further 20 selection seeds: 10/11 episodes completed laps before the
check script timed out (reward ~910-930, frames 694-873 per completed lap), one outright failure (seed
862526022: reward 146.2, tile_frac 0.25, got stuck without crashing, ran out of the 1000-step budget) — roughly
a 90% single-track success rate on this quick sample, consistent with the FastCarRacing verify number within
noise. Accepted as the expert for phase-2 data collection; the occasional hard-track failure is expected for a
v1 controller and is fine to carry into the BC data (DAgger rounds will show whether the student CNN needs to be
more robust than its teacher, or whether the hard tracks need a second expert pass with different gains).

**CORRECTION (session 4, per the owner's review)**: every number above (925.7 CMA fitness, 100% on 16 seeds,
10/11 on 20 more seeds) was measured on `selection` seeds — the tune seeds AND the verify seeds are BOTH a
subset of `common/seeds.json`'s `selection` list (confirmed programmatically), not a disjoint held-out set.
**The expert's lap rate on fresh TRAIN seeds is ~96-97%, not 100%** (96.0% on 50 fresh train seeds in the
speed-tradeoff experiment below, 97.0% on 200 fresh train seeds in the recovery-mode experiment later in this
file) — cite the ~96-97% train-seed number as the expert's real reliability, not the 100%/10-11 figures above,
which reflect selection seeds the tuning process itself was optimized against.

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
| expert (privileged, NOT comparable; 100% was on selection seeds used for tuning, ~96-97% on fresh train seeds) | 922.6 | 8.1 | 100%† | ~768 | 0 |
| published PPO (BRIEF.md, 1M steps) | 873.8 | 48 | — | — | — |
| published DQN | 872.5 | 134 | — | — | — |
| published SAC | 787.7 | 120 | — | — | — |

One DAgger round alone (not even a full loop of several rounds) moved Agent A from 55% to 90% lap completion
and a reward mean that now edges past the published DQN and SAC numbers and is within noise of published PPO.
predict() cost ~1.4-1.5 ms/call on CPU (1 thread) both times — negligible, well within any reasonable
inference budget.
**Decision**: `bc_v2` wired into `submission/Group_XX/Imitation_CNN/` (passes `validate.py`). A second DAgger
round is the clear next lever (2/20 failures remain on the 20-seed sample) if there's time before the freeze
deadline.
**CORRECTION (2026-12-22 session 3, see the forensic-replay entry below)**: this entry originally described
the 2 bc_v2 failures as "running out of the 1000-step budget mid-track, not driving off-road" — that was
WRONG, found by actually replaying the failing episodes instead of inferring the cause from `terminated=False,
truncated=True`. Both failures are unrecovered SPINS into the grass infield after a fast corner, which happen
to not trigger the env's own off-playfield termination (that only fires on leaving the much larger PLAYFIELD
boundary, not on leaving the ROAD onto grass) — so the episode just sits truncated at step 1000 looking
superficially like "ran out of time," when the real failure happened hundreds of steps earlier. See below for
the full replay.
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

## 2026-12-22 (session 3) — Forensic replay of bc_v2's two selection-seed failures

**What**: `expert/replay_failures.py` replays seeds 515761573 and 75074870 (the two bc_v2 selection-seed
episodes that don't complete a lap) through the real unmodified env with bc_v2's actual submitted
`agent.py`, logging privileged telemetry every frame purely for diagnosis (tile count, car speed/angular
velocity, per-wheel grass contact, nearest-track-point lateral offset and heading error) — never used to
drive or train, only to read after the fact where tile progress stops and what the physics were doing then.
Saved observation-frame PNGs bracketing the stall to `results/evidence/<seed>/`, inspected visually.

**Result — seed 515761573** (ends at tile 83/300 ≈ 28%, episode runs the full 1000 steps,
`terminated=False truncated=True`): tile progress is fine and FAST through step 258 (speed ~68 units/s,
hard steering through a sharp turn). Tile 83 is the LAST one ever gained. Starting at step 260, wheels begin
losing road contact (`grass_wheels` 0→2→4 by step 263) and heading error relative to the track's local
direction grows essentially without bound (-87°→-177° by step 278, then wraps through +177°→...→ full
rotations for the rest of the episode) while angular velocity stays elevated and mostly one-signed
(+3.2 to +6.2 rad/s) all the way to step 1000. Visually (saved frames): at step 258 the car is already at
the road's edge with the curve visibly bending away to its right while the car continues straight; by step
280 it's fully surrounded by grass with no road visible in frame; at step 988 (12 steps from the end) it is
STILL stranded deep in the grass infield, isolated from any road pixels. Speed decays from 68 to ~11 over
the stall (grass friction, not a deliberate stop). **Diagnosis: the car cuts straight off the apex of a fast
turn at tile 83, all four wheels leave the road, and it enters a sustained SPIN in the grass infield that the
policy never recovers from for the remaining ~740 frames** — not a benign "ran out of time."

**Result — seed 75074870** (ends at tile 252/315 ≈ 80%, also the full 1000 steps,
`terminated=False truncated=True`): tile progress is good through step 979 (last tile gained there). From
974 onward, steering is pinned hard left (-0.92 to -1.00) for an extended stretch while angular velocity
reverses sign mid-turn (-2.55 at step 974 → +3.98 by step 997 — a classic oversteer/skid signature, not a
smooth continued turn), and `grass_wheels` climbs 1→2→3→4 over the same window. Speed keeps INCREASING
through the stall (21.6→34.9 units/s) even as gas is also increasing (0.19→0.72) with all four wheels on
grass — consistent with wheel-spin (grass friction ≈0.6x road friction per `car_dynamics.py`, so flooring the
throttle off-road doesn't convert to track progress). Visually: at step 979 the car is already angled across
the road/grass boundary, sliding off tangentially rather than perpendicular; by step 999 it's sitting in a
grass pocket between two diagonal road strips, consistent with cutting across the apex of a tight corner and
ending up in the infield rather than following the road around it. **Diagnosis: oversteer/skid while
cutting a tight corner under sustained hard steering + rising throttle, ending in a grass-bound wheel-spin
that never finds its way back to the road** — same family of failure as the other seed (fast-corner traction
loss → unrecovered off-track spin), different track geometry.

**Both failures are exactly the modes the assignment brief explicitly warned about** ("steering oscillation,
wheel-spin when accelerating in turns, and recovery after leaving the road") — not an artifact of the 1000-
step cap. The earlier wording in this file claiming "running out of the 1000-step budget... not driving
off-road" was WRONG and has been corrected above; the budget just happens to be what eventually ends these
episodes, 700+ and 20+ frames respectively after the actual, unrecovered failure.

**Why this matters for DAgger round 2**: bc_v2's training data (original BC + round-1 DAgger, where the
"visited states" come from bc_v1's own rollout) apparently never included a SUSTAINED, severe, all-four-
wheels-on-grass post-spin state held for many consecutive frames — if it had, the student would have at
least SOME exposure to what recovering from one looks like, rather than oscillating ineffectually for the
entire remainder of the episode. This directly motivates checking whether deliberately manufacturing such
states (short perturbation bursts, not trained on, followed by the EXPERT demonstrating recovery, which WOULD
be trained on) is viable for round 2 — see the next entry for whether the expert can actually do that.

## 2026-12-22 (session 3) — Does the expert itself recover from a genuine off-road excursion? (checked BEFORE building the augmentation pipeline, per instruction)

**What**: `expert/test_recovery.py`. Drove the tuned expert (via `FastCarRacing(render=False)`, privileged
state, no pixels needed) until it was genuinely mid-corner — own steer command ≥0.8 AND the car already
physically rotating (`|angular_velocity|≥1.0`, not just pure-pursuit's lookahead anticipating a turn before
the heading has changed) AND speed ≥30 — then overrode the action to straight-ahead + full throttle (the
actual mechanism behind both real bc_v2 failures: failing to turn through a fast corner) for a short burst
(13-25 frames, swept), discarding trials where the burst didn't produce a genuine excursion (<2 wheels off
the road). Then handed control BACK to the expert for an INDEPENDENT, generous budget (900 more frames, not
sharing the original 1000-step episode limit, to avoid conflating "did it fit in the remaining budget" with
"can it recover at all") and checked whether the rest of the lap still got completed.
**Why**: the owner's explicit instruction — "Check first that the expert itself recovers from such states; if
it does not, its labels there are useless" — before spending collection time generating perturbation-labeled
training data from states the expert can't actually demonstrate escaping.
**Result**: **1/52 (2%) of genuine excursions (≥2 wheels off-road for 13-25 frames at corner speed) led to a
completed lap afterward.** Broken down by burst length: 18 frames → 0/13 (0%), 20 frames → 0/19 (0%), 25
frames → 1/20 (5%). The typical outcome is NOT "stuck motionless" — tile fraction creeps forward very slowly
(e.g. 0.14→0.17, 0.52→0.56 — roughly 10-12 tiles gained over the entire 900-frame recovery budget, vs the
expert's normal pace of ~300 tiles in 768 frames, about 35x slower) — the car is trapped in a confined grass
pocket making only incidental progress, not actually resuming controlled driving. A couple of trials (2/52) DID
escape cleanly and go on to large positive rewards (320.7 and, in an earlier less-isolated version of this
test, 515.9) — so recovery isn't literally impossible, just rare, and I have no principled way yet to tell in
advance which excursions are in the escapable minority.
**Decision**: do NOT build the perturbation-burst DAgger augmentation the original plan called for — the
expert cannot reliably demonstrate the recovery behavior we'd want to teach from genuinely severe (≥2-wheel,
sustained) off-road states, so per the owner's own stated criterion its labels there would be useless (worse:
training on 98% "crawls, barely moving" labels could actively teach the student that's an acceptable response
to being off-road). **DAgger round 2 proceeds as standard DAgger instead** (fresh train seeds, student drives,
expert relabels every frame it visits, same method as round 1, no synthetic perturbation) — this still helps
indirectly, by exposing the student to more labeled examples of the APPROACH to fast corners (where the
expert's label is "brake earlier/harder"), which is the actual lever available here: prevent the entry into
the unrecoverable state, since escaping it isn't reliably available even to the privileged expert.

## 2026-12-22 (session 3) — DAgger round 2: standard DAgger, fresh seeds — REGRESSES overall, bc_v3 NOT shipped

**What**: `agents/agent_A_imitation/dagger_collect.py` with bc_v2 as the driving policy, on fresh `train`
seeds 400-500 (disjoint from BC's 0-299 and round 1's 300-399) — 100 episodes, 78,953 frames, expert relabels
every frame bc_v2 visits. bc_v2 completed 95/100 (95%) laps while generating this data (informative on its own:
consistent with the ~84-90% range seen elsewhere, not the inflated 20-seed 90% sample). Retrained from scratch
on ALL data combined (original BC + round 1 + round 2 = 394,230 frames) for 15 epochs → `bc_v3`. Evaluated
**bc_v2 and bc_v3 on ALL 50 `selection` seeds** (not 20 — per the owner: 20 is too few to separate 90% from
95%), same seeds, same real unmodified env, paired per-seed comparison.
**Result** (n=50 both, paired):

| | reward mean±std | median | min | p5 | laps completed | frames/completed lap |
|---|---|---|---|---|---|---|
| bc_v2 | 832.8±221.4 | 918.5 | 152.3 | 195.0 | **84.0% (42/50)** | 783.9 |
| bc_v3 | 800.6±251.8 | 918.5 | 138.2 | 163.1 | **74.0% (37/50)** | 779.6 |

The first thing the full 50-seed run revealed, independent of bc_v3: **bc_v2's real selection-set lap rate is
84% (42/50), not the 90% (18/20) the original 20-seed sample suggested** — exactly the owner's warning that
20 seeds is too few to separate 90% from 95% (it also wasn't enough to separate 90% from 84%, in the other
direction). bc_v2's failed seeds (8): 75074870, 515761573, 862526022, 1323103820, 1702075077, 1707591214,
1788834889, 1885099732.

**bc_v3 fixed 4 of bc_v2's 8 failures** (75074870, 1323103820, 1702075077, 1707591214 — all now complete with
rewards 910-923) **and had 9 seeds fail that bc_v2 had completed fine** (88316800, 420404787, 578774078,
607150564, 1238342891, 1438643110, 1452003886, 1717688737, 1765219660). Net raw count: -5 laps (37 vs 42).

**CORRECTION (session 4, per the owner's review)**: "bc_v3 regressed" as stated above OVERCLAIMS what 13
discordant pairs (9 broke, 4 fixed) actually show. Exact McNemar test on the discordant pairs: **p = 0.27** —
not significant at any conventional threshold, so the 9-vs-4 split is consistent with noise, not a
demonstrated regression. Separately, bc_v3's validation loss was STILL DECREASING at epoch 15 with a constant
learning rate (no sign of plateauing), meaning it was likely undertrained rather than genuinely worse —
15 epochs may simply not have been enough for this larger, 3-source combined dataset. **Correct statement**:
bc_v3's apparent worse performance is not statistically distinguishable from bc_v2 given this sample size, and
is plausibly an undertraining artifact rather than evidence that DAgger round 2 made the student worse.

**Decision (per the owner's stated rule — "ship bc_v3 only if it completes more laps, or the same number
faster")**: **bc_v3 is NOT shipped.** `submission/Group_XX/Imitation_CNN/` keeps bc_v2's weights, unchanged.
`student_files/validate.py` re-confirmed passing with bc_v2 still in place. **(session 4 note: with the
McNemar p=0.27 and undertraining finding above, "not shipped" was still the RIGHT call procedurally — bc_v3
did not clearly complete more laps, which is the stated bar — but the REASON is "not yet shown to be better,
possibly just needs more epochs," not "DAgger round 2 made it worse.")**
**Why bc_v3 looked worse (CORRECTED, session 4)**: ~~round 2's data comes from a MUCH higher-success driving
policy... diluted the correction signal~~ — this dilution hypothesis is not needed to explain the result: an
undertrained model (val loss still falling at epoch 15) naturally looks noisier/worse on held-out episodes
than a model trained to convergence, and the 9-vs-4 split is within noise (p=0.27) anyway. The dilution idea
remains plausible but is unconfirmed and no longer the leading explanation.

## 2026-12-22 (session 3) — Expert speed/reliability trade-off (task 4, train seeds, teacher NOT switched)

**What**: `curve_speed_gain` sets how hard the expert brakes for curvature (`target_speed =
v_max / (1 + curve_speed_gain * curvature)` — LOWER gain = higher allowed corner speed). Swept
`curve_speed_gain` down to {0.85x, 0.7x, 0.55x, 0.4x} of the shipped tuned value (3.09), measured on 50 fresh
`train` seeds (seeds 1200-1250, unused elsewhere this session), real reward/laps/frames via
`FastCarRacing(render=False)` (cheap, no pixels needed, same approach as CMA-ES tuning).
**Result**:

| variant | reward mean±std | laps completed | mean frames/completed lap |
|---|---|---|---|
| baseline (shipped) | 893.1±147.5 | 96.0% (48/50) | 768.2 |
| curve_speed_gain ×0.85 | 685.0±325.6 | 60.0% (30/50) | 734.2 |
| curve_speed_gain ×0.7 | 604.0±330.5 | 44.0% (22/50) | 690.5 |
| curve_speed_gain ×0.55 | 389.4±316.7 | 18.0% (9/50) | 674.8 |
| curve_speed_gain ×0.4 | 20.6±43.3 | 0.0% (0/50) | n/a |

Two things worth noting: (1) the shipped expert itself is 96% (48/50) on this FRESH train-seed slice, not
literally 100% — its earlier "100% on a 10-seed selection slice" result was on a smaller sample, same lesson
as bc_v2's 20-vs-50-seed gap above. (2) The speed/reliability trade-off is immediate and steep: even the
mildest tested change (15% higher allowed corner speed) nearly HALVES completion (96%→60%), for a gain of
only ~34 frames (768→734, ~4.4%) on the laps that still complete. There is no tested regime where completion
stays near-100% while getting meaningfully faster — it degrades fast and close to monotonically.
**Decision (per instruction, NOT switching teachers without telling the owner)**: recommend keeping the
currently-tuned expert as the data-generation teacher — the trade-off curve shows no attractive middle
ground, and the assignment's objective is lexicographic (finish every lap, THEN minimize frames), so trading
away ~36 percentage points of completion for a ~4% frame-count improvement is the wrong direction even before
accounting for how that unreliability would propagate into noisier DAgger labels for Agent A. **This is a
recommendation only — the owner should confirm before any teacher change actually happens.**

## A lap only counts when EVERY tile was touched (2026-12-22, 23:01)

CarRacing checks the 95% rule only at the FIRST contact with tile 0. The car starts on tile 0 (40/40 train seeds: visited within 3
frames), so the rule never fires and the episode ends only when all tiles are visited. One skipped tile = no lap.

ppo_v2, 20 train seeds, deterministic, real step limit:

| checkpoint | laps | frames/lap | round finished but tiles missing | lost control or stuck |
|---|---|---|---|---|
| best (update 199) | 10/20 | 698 | 4 | 6 |
| update 420 | 6/20 | 654 | 6 | 8 |

(An episode with a finished round and a later spin on grass is counted under "tiles missing" only if it never left the road for
more than 60 frames.) The policy gets faster and cuts more corners, because one skipped tile costs only about 3 reward and a lap
has no value of its own.

## Agent B stage 2: ppo_v3 continues ppo_v2 with goal shaping (started 2026-12-22, 23:03)

Training reward only: -10 per tile the car passes without touching it (at most 5 per decision), +50 for a finished lap. Checked on 8
episodes: the missed-tile counter equals the unvisited tiles in 4 of 4 full rounds with missing tiles or clean PPO laps, and is 0
for 3 expert laps. Evaluation uses the plain reward. Also changed: rollout 2048 per env (KL was at the limit in most updates),
minibatch 512, evaluation on 20 selection seeds. Starts from the ppo_v2 weights at 1.35M decisions, budget 7M. The report has to
show both stages in the learning curve.

## 2026-12-22 (session 4) — Expert recovery mode: why it couldn't recover, the fix, and measured results

**Why the expert had no recovery (root cause, per the owner's review)**: (1) normal driving always asks for
`target_speed` computed from `v_max` (93.3) scaled down only by CURVATURE, never by road/grass contact — once
off the road (much lower friction), the controller still requests a high speed, so the wheels spin rather than
converting throttle into forward progress; (2) `_nearest_index` only ever searched a narrow forward window
(-5..+40 track points from the last known index) — a large excursion can land the car far enough away that
EVERY point in that window is still "nearest" only in a locally-wrong sense, and the controller stays locked
onto a wrong target indefinitely since nothing ever triggered a wider search.

**Fix** (`expert/expert_controller.py`, `ExpertParams` recovery_* fields): a recovery branch, computed AFTER
the normal targeting math (so it costs nothing when inactive) and triggered when ANY of: >=2 wheels off-road,
heading error vs the normal target >=1.0 rad, slip angle (angle between heading and velocity direction) >=0.9
rad at speed >=5 m/s, or the windowed nearest-point search is itself >20 car-units away ("lost"). When
triggered: re-anchor with a FULL track search (not the narrow window), find the FIRST tile the env's own
`road[i].road_visited` says is still unvisited (not just "nearest point on the centerline" — rejoining
anywhere PAST the first unvisited tile skips it, and per the "every tile" rule that loses the lap regardless
of how good the driving looks afterward), aim at a short lookahead past that tile, and run a low, FIXED target
speed + gentle gas (no curvature-based acceleration at all while recovering). **Normal driving is a completely
separate, untouched code path** — verified bit-exact against the pre-recovery-mode controller on 5 seeds
(0.0 max action difference over 646-851 steps each, including the two seeds forensically diagnosed in the
"Forensic replay" entry above), so every existing BC/DAgger label generated before this session remains valid.

**Tuning** (`expert/tune_recovery_speed.py`, `expert/tune_recovery_gas.py`): grid sweep on TRAIN seeds 1600-1660
(disjoint from the official 52-case report below). `recovery_target_speed` swept {10,14,18,22,25}: monotonic
12%→27%→36%→46%→48%, picked 25 (the top of the owner's suggested 10-25 range). `recovery_gas` swept at that
speed, {0.25,0.40,0.55,0.70}: **non-monotonic, sharp cliff** — 48%→58%→3%→0%. Too much gas while still
partially on low-friction grass apparently reintroduces a skid/loss-of-control rather than helping escape
faster. Picked `recovery_gas=0.40` (58% on the tuning set).

**Report 1 — same 52 induced-excursion cases as the pre-recovery-mode test** (`expert/test_recovery.py`,
identical corner-detection + burst-injection logic, train seeds 900-960, confirmed to reproduce the exact same
52 cases since normal-driving corner-detection is bit-identical): **35/52 (67%) now recover to a finished
lap**, up from the pre-recovery-mode **1/52 (2%)**. Breakdown by burst length: 18f→69%, 20f→68%, 25f→65% (flat
across severity, unlike before where it cratered with longer bursts). A few near-misses are visible in the
raw data (e.g. seed 928011670: tile_frac 0.14→0.97, didn't quite reach every tile before the post-burst
budget ran out) — real partial credit exists even among the "not finished" cases, not captured by the binary
pass/fail count.

**Report 2 — 200 FRESH train seeds (1700-1900), NO artificial perturbation, pure natural driving**
(`expert/recovery_200seed_test.py`), same controller with recovery thresholds set unreachable ("before") vs
the tuned values ("after"):

| | laps completed | reward mean±std | mean frames/completed lap |
|---|---|---|---|
| before (recovery off) | 97.0% (194/200) | 909.9±85.4 | 766.7 |
| after (recovery on) | 98.5% (197/200) | 922.6±7.9 | 768.8 |

3 seeds fixed (1763776076, 1782251793, 1800657659), **0 seeds broken** — a clean, strictly-positive result
with no detected downside even outside the artificially-induced test cases. Reward std dropped sharply
(85.4→7.9), consistent with the handful of natural hard-slide failures being the main source of variance.
Frames/completed lap barely moved (+2.1, ~0.3%) — recovery is a rare safety net, not something that changes
normal-driving pace.

**Decision: recovery works in clearly more than half of the induced-excursion cases (67% > 50%) — proceed to
DAgger round 3 (task 2).** All data: `results/recovery_speed_sweep.json`, `results/recovery_gas_sweep.json`,
`results/expert_recovery_test_BEFORE.json` (old 1/52 run, kept for the paired comparison),
`results/expert_recovery_test.json` (new 35/52 run), `results/recovery_200seed_before_after.json`.

## 2026-12-22/23 (session 4) — Stale-label detection (task 2) and DAgger round 3 collection

**Stale-label detection** (`expert/flag_stale_labels.py`): round 1 and round 2 labels were generated by the
OLD expert (no recovery mode) while the car was sometimes off-road — those labels reflect pre-recovery-mode
behavior (ask for a high speed regardless of road contact) and shouldn't be retrained on now that we know
better behavior is available for those states. The actual DRIVING action used to advance the env at each
collection step was never stored (only the LABEL was, since dagger_collect.py stores the relabel target, not
the student action that stepped the env) — so exact physics replay to recompute "was this frame off-road" is
not possible from the shards alone. Instead: a PIXEL heuristic on the stored observation itself. CarRacing-v3
always draws the car at the same fixed screen position (the camera follows the car), so checking the
green-vs-gray color fraction in a small window around that position (rows 60:80, cols 38:58) directly reveals
whether the car was surrounded by grass at that frame, using only data already in the shard (no re-simulation
needed). Calibrated against known clean on-road frames (fraction 0.0-0.14) vs a known deep-in-grass frame
(0.92) — clean separation, threshold 0.5. Result: **26,460 frames flagged stale and DROPPED entirely** from
training (not down-weighted — simpler to implement correctly, no per-sample weight plumbing through the
DataLoader/loss needed): 22,690/82,215 (27.6%) of round 1, 3,770/78,953 (4.8%) of round 2 (round 2's lower
rate tracks bc_v2's much higher success rate than bc_v1's during their respective collection runs). Wired
into `agents/agent_A_imitation/dataset.py`: for each shard, loads a sibling `.stale_mask.npy` if present and
excludes those specific frame indices when building the training index.

**DAgger round 3 collection** (`agents/agent_A_imitation/dagger_collect_v3.py`, 100 episodes, fresh train
seeds 500-600, bc_v2 driving): standard DAgger (student drives, the NEW recovery-capable expert relabels
every frame) until the student hits a corner-like state (own-opinion steer ≥0.5, angular velocity ≥0.5,
speed ≥20 — loosened from the expert-calibrated thresholds used for Task 1's test, since bc_v2 drives more
gently than the expert and rarely reaches the expert's own aggressive corner-entry regime; a step-700
fallback trigger guarantees every episode gets disturbance exposure even if the student never matches the
corner condition organically), then injects a short burst (15-22 frames, straight + full throttle — "failed
to turn", the actual mechanism found in the forensic replay) that is **never recorded as a training example**
(no observation/action pair logged for any frame during the burst, matching the instruction not to train on
the disturbance itself). After the burst, each episode independently (coin flip) either lets the **expert take
over and drive the rest of the episode** (clean, successful recovery demonstrations when it works — the
expert's own recovery success rate on this specific collection run was consistent with Task 1's ~67%
figure) or hands control back to the **student**, continuing standard DAgger (visits the student's own
post-mistake distribution, however good or bad, with the expert still relabeling). A frame-stack
correctness fix: the stored sequence gets an artificial "episode boundary" (frame index reset to 0) right
after each disturbance, so `dataset.py`'s windowing never mixes pre- and post-disturbance frames into one
false temporal stack.
**Collection result**: 90,746 frames, 93/100 episodes disturbed (48 expert_takeover, 45 student_continues),
raw lap completion 36/100 (36%) — expected to be LOW and not directly meaningful on its own, since 93% of
these episodes were deliberately forced into a severe mid-corner excursion; it is NOT a measure of bc_v2's or
the expert's normal quality, just confirmation the disturbance mechanism reliably produces hard states
(consistent with Task 1's ~65-67% expert recovery rate from similarly severe induced excursions).

## 2026-12-22/23 (session 4) — bc_v4 training (task 3): episode-split validation, cosine LR, early stop, GPU-vs-CPU speed lesson

**Changes to `train_bc.py`/`dataset.py`** (per the owner's instructions): (1) validation split is now by
EPISODE, not by frame — `episode_split()` shuffles whole episodes and holds out 10% of them, because
neighbouring frames within an episode are near-duplicates and a random per-frame split leaks them across the
train/val boundary, hiding real overfitting (exactly the mechanism behind bc_v3's val-loss curve looking
better than it should have). (2) Cosine LR decay (`CosineAnnealingLR`, T_max=epochs) plus early stopping
(patience=6 epochs without val-loss improvement) so training doesn't stop at an arbitrary fixed epoch count
with a constant LR still visibly decreasing (bc_v3's exact problem). (3) `BCDataset` rewritten for speed:
`rgb_to_gray` is now called ONCE per episode (vectorized over the whole episode) instead of once per frame,
and the whole per-episode frame-stack window is precomputed ONCE via `numpy.lib.stride_tricks.sliding_window_view`
(a zero-copy strided view, not a real copy) so `__getitem__` is a cheap slice instead of rebuilding a
concatenate+pad window on every access.
**GPU vs num_workers lesson (measured, real mistake caught and fixed)**: first attempt used
`num_workers=2` to parallelize data loading, following the "load data faster rather than train less"
instruction — this made things WORSE, not better: Windows uses `spawn` (not `fork`) for multiprocessing, so
each DataLoader worker process gets its OWN full pickled copy of the dataset rather than sharing memory with
the parent. For a dataset this size (458,516 frames) that meant 4 extra python processes at ~4-5 GB each
(confirmed via `Win32_Process`/`ParentProcessId`, all children of the training process — safe to kill), and
epoch 1 took 482.8s (slower than a plain single-process run, from the one-time per-worker reconstruction
cost) while RAM dropped to 8.3 GB free. Killed those processes (freed RAM back to 29+ GB, confirmed ppo_v3
unaffected), reverted to `num_workers=0`, and the REAL speed fix (the `sliding_window_view` rewrite above)
delivered the actual improvement without the multiprocessing cost.
**CPU vs GPU for THIS larger dataset**: first launch used `--device cpu` (deliberately avoiding the GPU to
leave headroom for ppo_v3) — epoch 1 took 609.2s. Checked GPU headroom (1.4-1.7 GB free throughout, above the
0.7 GB floor, and the recap job doesn't need GPU priority until 11:00 on 23.12, ~10 hours away at the time) and
switched to `--device cuda`, resuming cleanly from the epoch-1 checkpoint (`torch.load(..., map_location=device)`
handles the CPU→GPU state-dict transfer transparently) — epochs 2-4 took 187.3s, 154.6s, 140.3s: **a ~3.3-4.3x
speedup**, while ppo_v3's own update time stayed flat (~34-36s/update) throughout, confirmed no slowdown.
**Status at end of session**: training in progress, result in the next entry.

## bc_v4 and ppo_v3 on 50 selection seeds (2026-12-23, 02:15; CPU, submission template, real env)

| agent | laps | frames/lap | reward mean / median / min |
|---|---|---|---|
| bc_v2 (shipped) | 42/50 | 783.9 | 832.8 / 918.4 / 152.3 |
| bc_v4 (epoch 12, val loss 0.02075) | 42/50 | 780.6 | 849.3 / 918.8 / 137.0 |
| ppo_v3 update 359 | 36/50 | 657.8 | 850.6 / 930.6 / -6.0 |

- bc_v4 vs bc_v2: 3 against 3 discordant seeds, p = 1.0. No improvement, so bc_v2 stays in the submission.
- PPO vs bc_v4: 7 against 13, p = 0.26. On the 29 tracks both finish PPO needs 132 frames less. Of PPO's 14 failures, 10 end with more
  than 90% of the tiles (skipped tiles), 4 lose control before 15%.

**Training-side evaluation was misleading.** Update 359 finished 19/20 in training-side evaluation (GPU) and 15/20 on the same seeds with
the submission template. Not a bug: the training env on the CPU gives exactly the template's result on all 20 seeds, action by action.
GPU and CPU differ in the last float digits, actions differ by more than 1e-3 after 31 to 85 decisions, and the laps end differently.
Consequences: (1) 20 seeds, one run each, cannot rank checkpoints; (2) the maximum over many noisy evaluations is biased upwards;
(3) checkpoints are now chosen by common/snapshot_eval.py (CPU, 50 seeds). The final numbers must come from the untouched test seeds.

## ppo_v3 update 519 wired into the submission; nan bug fixed (2026-12-23, 13:10)

- The night's jobs stopped at 02:32 (update 564) when the Hermes gateway went down; they were its child processes. They are now started
  detached from it.
- validate.py rejected the PPO agent: both softplus outputs can underflow to 0 and the Beta mode becomes 0/0 = nan. Seen in the first
  frames only (2 frames on 2 of the 3 failed tracks of update 519, none in the 14 failed tracks of update 359), so it does not explain
  the failures. Fixed in model.py and agent_template.py with a 1e-6 term; eval_harness.py now raises on invalid actions.
- Update 519, CPU, 50 selection seeds: 47/50 laps at 656.9 frames before the fix, 46/50 at 658.3 after it. Reward 921.9 mean, 590.7 min.
  Update 519 was picked from several evaluations on these seeds, so the number is slightly optimistic. Test seeds decide.

## Submission rebuilt; the imitation agent is now the mean of three networks (2026-12-23, 508-yaris session)

- Selection rule: more laps wins, on equal laps the faster agent wins. bc_v2 42/50 at 783.9 frames, bc_v4 42/50 at 780.6, mean of
  bc_v2+v3+v4 42/50 at 765.9 (13.7 frames faster on the 39 tracks that it and bc_v2 both finish). The mean of three replaces bc_v2.
- submission/ is generated by common/build_submission.py. Each agent folder has its own training/ code and a train.py that runs all stages.
- To make the old stages reproducible: `--no-goal-shaping` and `--init-from` (PPO stage 1 to 2), `--no-recovery` (expert of rounds 1-2).
  Defaults did not change, so the running ppo_v3 is not affected.
- `train.py --smoke` found a real bug: expert/run_collection.py never left its loop after the last shard. Fixed. The data were complete.

## Hypotheses for the improvement phase (written 2026-12-23 before any run; no new training needed)

Screen on fresh train tracks (seeds train[1900:2000], not used for labels or tuning), then measure only the best variant of each idea on the 50 selection
tracks. Selection rule as above. More variants on the selection tracks means a more optimistic number; the test tracks decide.

- H1 (PPO, weight averaging): 10 of the last snapshots' failures are mostly 1-3 skipped tiles that change from snapshot to snapshot. Averaging the weights
  of neighbouring snapshots should remove this noise at no inference cost. Expected: more laps than the single snapshots.
- H2 (PPO, mean action of 3 good snapshots): same reason, works even if the weights are too far apart to average.
- H3 (PPO, decide on every frame at inference): NOT expected to work, the frame stack was trained at 2-frame spacing. Only with the stack kept at that spacing.
- H4 (imitation, less gas): its failures are spins at corner exits. Scaling gas (0.8-0.95) while steering hard should cost little time and prevent some.

## ppo_v3 finished; update 1039 submitted (2026-12-23, 19:05)

- 1139 updates, 7.0 M decisions, 11.3 h wall time over both stages. Table: results/agent_B_ppo_v3_snapshots_cpu50.csv.
- Update 1039: 47/50 laps, 652.2 frames, lowest reward 873.9. It beats update 519 (46/50, 658.3) and replaces it. All three failures are 0.3-2.6% missed tiles.
- Neighbours (999: 45, 1079: 43, 1119: 44, 1138: 43) show the noise between snapshots. Best of 18 measurements on the same 50 tracks, so 47/50 is optimistic.

## Screening on train[1900:2000], 100 tracks each (2026-12-23, 20:15; results/screen/)

| variant | laps | frames/lap |
|---|---|---|
| im_gas100 (submitted imitation agent) | 88 | 757.4 |
| im_gas80 / im_gas60 / im_gas40 | 100 / 100 / 100 | 758.5 / 758.3 / 757.9 |
| ppo_u1039 (submitted) | 93 | 621.1 |
| ppo_u519 | 83 | 633.4 |
| ppo_avg_999_1039_1079 / last3 / last5 / last8 | 92 / 93 / 93 / 90 | 619.9 / 622.9 / 623.5 / 618.1 |
| ppo_ens_519_999_1039 / ens_last3 | 89 / 92 | 623.3 / 621.4 |

- H4 confirmed: gas times (1 - c*|steer|) fixes all 12 failures and breaks none (exact McNemar p < 0.001), at no cost in speed, and for all three
  values of c. The failures were spins from gas in corners. These tracks were never used for imitation data or expert tuning. im_gas40 goes to the selection tracks.
- H1 and H2 rejected: no average beats update 1039. They are not measured on the selection tracks.
- H5 (written before the run): the same gas rule in the PPO agent. Its failures are mostly skipped tiles; a little less gas in corners may keep the car
  on the tiles, probably at a small cost in frames. Values 0.8, 0.6, 0.4, screened on the same 100 tracks.

## Gas rule in the submitted imitation agent (2026-12-23, 20:45)

- im_gas40 on the 50 selection tracks: 50/50 laps, 779.4 frames, lowest reward 907.7 (before: 42/50, 765.9, 173.3). It replaces the agent without the rule.
  The 13.5 extra frames come mostly from the hard tracks, which now count as finished laps.
- H5 so far: ppo_u1039_gas40 94/100 at 632.3 frames, gas60 88/100 at 623.1, reference 93/100 at 621.1. No consistent effect.
- H3 is tested as well (written before the run): decide on every frame, stack taken from every second frame. Shorter reaction time, expected gain small.

## Public track 123: the submitted imitation agent misses two tiles (2026-12-23, 21:05)

validate.py passes, but on seed 123 the agent with gas cut 0.6 leaves the road edge for 8 frames, skips tiles 71 and 72 of 322 and gets no lap (reward 893.8).
With cut 0, 0.2 and 0.4 it finishes (882, 890, 888 frames). Seeds 42 and 123 are report-only in our protocol, so this does not change the choice, which was
made on train[1900:2000] and the selection tracks before this was seen. It shows that the rule removes spins, not every failure.

## Freeze (2026-12-23, 21:20)

- H3 rejected: deciding on every frame gives 88/100 at 618.2 frames (reference 93/100 at 621.1).
- H5 rejected: gas80 92/100, gas60 88/100, gas40 94/100 on the train tracks; gas40 on the selection tracks 43/50 at 650.2 frames, below the 47/50 of update 1039.
- Frozen: Imitation_CNN = mean of bc_v2+v3+v4 with gas times (1 - 0.6 |steer|); PPO_Beta = ppo_v3 update 1039. Next: the single run on the 100 test tracks.

## Final test run (2026-12-23, 21:18-21:48; 100 test tracks, once, both agents one after the other, nothing else running)

| agent | laps | frames/lap | reward mean / SD / min | predict ms |
|---|---|---|---|---|
| Imitation_CNN | 100/100 | 756.8 | 924.3 / 6.7 / 904.9 | 3.36 |
| PPO_Beta | 92/100 | 624.1 | 922.8 / 94.0 / 31.5 | 0.75 |

8 tracks finished only by the imitation agent, 0 only by PPO (exact McNemar p = 0.008). On the 92 common tracks PPO is 129 frames faster.

# Round 2, from 2026-12-23 22:05

Goal on 200 new selection tracks: both agents finish at least 98% of the laps, Imitation_CNN below 650 frames, PPO_Beta in fewer frames than v1.
A new agent replaces v1 if (a) it reaches its goal, or (b) it finishes more laps on the same tracks, or as many laps and faster. Rule (a) was added on
23.12 at 23:50, before any result of the new agents was known.

v1 is frozen as git tag `v1-teslim`. New tracks: selection2 (200), test2 (100). Hypotheses, written before the runs:

- R1 (teacher): the hand-written teacher needs 757 frames, PPO from pixels 624. A policy trained with PPO on simulator state (no rendering, about 2,500-6,000
  decisions/s instead of 180) should finish more than 98% of the laps in about 600 frames. Its inputs cover only what the image shows (11 tiles ahead, indicator bar),
  so that a network that sees pixels can copy it.
- R2 (distillation): a CNN trained with on-line DAgger on that teacher reaches at least 98% laps below 650 frames. This becomes the new Imitation_CNN.
- R3 (PPO stage 3): continuing update 1039 with episodes that end at the first missed tile, a lower learning rate and averaged weights finishes at least 98% of the
  laps without getting slower. PPO_Beta takes nothing from the teacher.
- Rendering: race/render.py, pixel-identical on 4,187 frames including grass and spins, 156 frames/s against 31-54 for gymnasium under the same load.

### R1, first run t1 (2026-12-23, 22:17-22:40)

100/100 train tracks after 5 minutes (742 frames), 700 frames after 17 minutes. In training 30% of the episodes failed, exactly the share with a disturbance (6-15
frames of random steering and gas): nobody can recover from those. t2 continues from t1/best.pt with a milder one (steering off by up to 0.7 for 4-10 frames).

### t2 stopped: it got slower (2026-12-23, 23:05)

704 -> 750 -> 745 frames after 3.7 M decisions, laps unchanged at 99-100/100. With gamma 0.997 the discount no longer pays for speed, and time had no price of its own.
Next: price per frame 0.02 / 0.04 / 0.08 (one tile pays 0.1; at full speed a frame brings about 0.05), gamma 0.995, disturbance 0.3, each 6 M decisions from t1/best.pt.
Expected: at least one below 680 frames with 98+/100 laps. The best (1% laps = 12 frames) goes on as t3 for 40 M decisions, then distillation d1 (runs/chain2.sh).

### Baseline and sweep, first numbers (2026-12-23, 23:30)

- v1 PPO_Beta on selection2: 186/200 laps, 635.4 frames, 13 of 14 failures with at least 98% of the tiles (results/round2/).
- s0.02 (frame cost 0.02): 678 -> 661 -> 657 -> 658 frames at 99-100/100 laps within 25 minutes. The price per frame does what the discount did not.
- low_priority() failed silently on 64-bit Windows (missing ctypes types); jobs ran at normal priority and slowed Hermes down. Fixed.

### v1 baseline on selection2 (2026-12-23, 23:42)

| agent | laps | frames/lap | reward |
|---|---|---|---|
| v1 Imitation_CNN | 200/200 | 768.5 | 923.2 |
| v1 PPO_Beta | 186/200 | 635.4 | 933.4 |

Sweep so far: s0.02 ends at 652.5 frames (100/100), s0.04 is at 645.2 after a fifth of its budget.

### Sweep result and t3 (2026-12-24, 00:20)

| frame cost | laps (train[-100:]) | frames |
|---|---|---|
| 0.02 | 100/100 | 652.5 |
| 0.04 | 97-99/100 | 625-630 |

0.08 was stopped after 0.4 M decisions. The two settings price a lost lap differently: with miss penalty 10, 1% laps are worth 12 frames at cost 0.02, but only 4-5 frames at
cost 0.04. t3: cost 0.04 with miss penalty 35 (again about 12 frames per 1%), from s0.04/best.pt, 30 M decisions. Expected: at least 99/100 laps below 630 frames.
Then distillation d1 (8 h) by itself (runs/chain3.sh).

### t3 finished, d1 running, p3 planned (2026-12-24, 08:30; written before p3 starts)

- t3 (02:50): 30 M decisions, 100/100 train tracks at 611.6 frames. Better than expected (99/100 below 630).
- d1 (02:50, 8 h, ends about 10:50): after 5.5 h 98-100% laps at 611-619 frames in training episodes without disturbances. Not a selection result yet.
- When d1 ends, runs/chain4.sh screens it (race/screen.py): final.pt and the last 3 snapshots as submitted agents on train[1800:2000], the best one
  (1% laps = 12 frames) once on selection2. Then p3 starts.
- p3 (R3), PPO from pixels, from ppo_v3 update 1039: 12 h, 24 environments, 384 steps, lr 1.5e-4 falling to 1.5e-5, clip 0.15, KL stop 0.015, no entropy bonus,
  gamma 0.995, averaged actor weights. The episode ends at the first missed tile; frame cost 0.04, miss penalty 35, lap bonus 5.
  Why: 13 of the 14 laps v1 loses on selection2 are lost by at most 2% missed tiles, and the old reward hardly punishes that.
  The two reward weights were tuned in the teacher sweep; weights, labels or data of the teacher are not used. The report has to say so.
  Must beat: v1 PPO_Beta on selection2, 186/200 laps at 635.4 frames. Goal: at least 196/200 below 635.4.

### d1 result: the new Imitation_CNN replaces v1 (2026-12-24, 11:08)

| checkpoint | train[1800:2000] | selection2 |
|---|---|---|
| snap_013 | 199/200, 616.3 | |
| snap_014 | 200/200, 615.7 | 200/200, 620.3 (reward 938.0) |
| snap_015 | 200/200, 615.8 | |
| final | 200/200, 618.8 | |
| v1 Imitation_CNN | | 200/200, 768.5 (reward 923.2) |

- R2 confirmed: goal was 196/200 below 650 frames. The student is 9 frames slower than its teacher (611.6 on other train tracks). Only snap_014 saw selection2.
- One network, so no gas rule is needed any more. It is also faster than v1 PPO_Beta (186/200, 635.4) on the same tracks.
- p3 started at 11:08 as planned: 316 decisions/s, so about 13.6 M decisions in 12 h.

### p3 interrupted by a reboot and resumed (2026-12-24, 13:23)

The computer was restarted by hand at 13:14. p3 stopped at update 274 and went on at 13:23 from its checkpoint of update 270 (7,442 s of 43,200 s) with the same settings.
Networks, optimizers, averaged weights and used time were restored; the environments started new episodes. Updates 271-274 were trained again.

### p3 result: R3 not confirmed, small gain only (2026-12-24, 23:41)

| checkpoint | train[1800:2000] | selection2 |
|---|---|---|
| snap_01400 / 01500 / 01600 | 193 / 197 / 194 of 200, 633.7 / 637.5 / 636.0 | |
| final | 197/200, 635.6 | 191/200, 637.6 (reward 930.2) |
| v1 PPO_Beta | | 186/200, 635.4 (reward 933.4) |

- The goal (196/200 below 635.4) is missed. By rule (b) (more laps on the same tracks) p3 replaces v1, but 5 laps of 200 are within the noise.
- 14.9 M decisions changed little: the share of finished training laps stayed at 93-98% from the first hour on, while the laps got slower (633 -> 650 frames).
  The higher penalty made the car careful, not better. Of the 9 failures 5 are skipped tiles, 4 are real losses of the road.

### R4: PPO from pixels from scratch with an auxiliary loss, run p4 (written 2026-12-24, 23:50, before the run)

- Why: with simulator state, PPO reached 99% laps at 625 frames in 12 M decisions; from pixels it stands still after 21 M. The reward is the same, so the bottleneck
  should be what the actor extracts from the image. The on-line student learned the same features from pixels within an hour.
- Change (race/pixel_ppo2.py): the actor's features also have to predict the simulator state that the critic sees anyway; hidden layer 512 instead of 256; 48 environments;
  disturbances in half of them. Phase 1 without a price per frame until 90% of the laps are finished, then 0.04 per frame and 35 per missed tile.
  No weights, labels or data of the teacher. The simulator state is used in training only and has to be named in the report.
- Budget: 30 h, about 35 M decisions, until about Sat 06:30. It is measured like p3 (screen on train[1800:2000], one candidate on selection2).
- Must beat p3: 191/200 at 637.6. Goal as before: 196/200 below 635.4. If it fails, p3 stays. If fewer than 90% of the laps are finished on Friday morning, it has failed.
- selection2 is then used for a third agent; the final numbers come from test2.

### p4 result and final test of round 2 (2026-12-26 06:58, written by common/finish_round2.py)

| agent | selection2 (200) | test2 (100, once) |
|---|---|---|
| Imitation_CNN (d1) | 200/200 at 620.3 | 99/100 at 615.0 |
| PPO_Beta (p4, snap_03400) | 199/200 at 624.6 | 98/100 at 621.2 |

R4 confirmed: the goal (196/200 below 635.4 frames) is met.
