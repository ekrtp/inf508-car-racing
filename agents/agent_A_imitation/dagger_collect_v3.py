"""DAgger round 3: standard DAgger (student drives, expert relabels every
frame) PLUS deliberately manufactured recovery exposure, now that the
recovery-capable expert can actually demonstrate recovery most of the time
(67% on induced excursions, see EXPERIMENTS.md "Expert recovery mode" --
the owner's explicit gate: "go on only if recovery works in clearly more
than half the cases").

Per episode: the student drives normally (env advanced by the student's own
action, expert relabels every visited state -- standard DAgger, same as
rounds 1-2) until it hits a genuine corner (own-steer-command + rotating +
fast, same detection as expert/test_recovery.py) at least `min_warmup`
steps in. At that point, a short disturbance burst (straight + full
throttle, "failed to turn" -- the real mechanism behind bc_v2's two
forensically diagnosed failures) overrides the action for a few frames.
THESE DISTURBANCE FRAMES ARE NEVER RECORDED (no (observation, action) pair
added to the buffers at all, labeled or not) -- the owner's explicit
instruction.

After the burst, each episode independently (coin flip) either:
  - "expert_takeover": the EXPERT drives (chooses AND executes the action)
    for the rest of the episode -- gives clean, complete recovery
    trajectories labeled by the expert's own successful driving.
  - "student_continues": hand control back to the STUDENT (standard DAgger
    again) -- visits the student's own post-mistake distribution, however
    good or bad its own recovery attempt is, with the expert relabeling.
Both halves keep recording (observation, expert_action) pairs normally
(this is exactly what DAgger always records -- only the disturbance itself
is excluded).

If the student never hits a qualifying corner in max_search steps, the
episode just runs as plain DAgger with no disturbance (still valid, useful
data).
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
import torch
import gymnasium as gym

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from agents.agent_A_imitation.model import SmallCNN, FrameStacker  # noqa: E402
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402


def load_student(ckpt_path: Path, device):
    model = SmallCNN().to(device)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def load_expert_params(params_file: Path) -> ExpertParams:
    data = json.loads(params_file.read_text())
    return ExpertParams(**data["params"])


def collect_round3(seeds, student, device, expert_params, rng, max_steps=1000,
                    min_warmup=40, max_corner_search=700,
                    corner_steer_threshold=0.5, min_ang_vel=0.5, min_speed=20.0,
                    burst_len_choices=(15, 17, 18, 20, 22), log_every=5):
    env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    expert = PurePursuitExpert(expert_params)
    stacker = FrameStacker()

    obs_buf, act_buf, seed_buf, t_buf = [], [], [], []
    ep_stats = []
    t0 = time.perf_counter()
    try:
        for i, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            raw = env.unwrapped
            expert.reset(raw)
            stacker.reset()
            total = 0.0
            t_local = 0  # frame index WITHIN this episode's recorded sequence (resets at 0, skips disturbance frames)
            disturbed = False
            mode_after_burst = None
            step = 0

            for step in range(max_steps):
                speed = float(np.linalg.norm(raw.car.hull.linearVelocity))
                ang_vel = abs(float(raw.car.hull.angularVelocity))
                expert_action = expert.act(raw)  # relabel target either way

                # decide whether THIS is the moment to inject a disturbance
                # (only once per episode, only in "student driving" phase):
                # either a genuine corner-like state, OR (fallback, guarantees
                # every episode gets disturbance exposure even if the
                # generally-gentler student never drives into a state matching
                # the corner thresholds) simply once max_corner_search is hit.
                is_corner = (abs(expert_action[0]) >= corner_steer_threshold
                             and ang_vel >= min_ang_vel and speed >= min_speed)
                is_fallback = step == max_corner_search
                if not disturbed and mode_after_burst is None and step >= min_warmup and (is_corner or is_fallback):
                    # --- inject the disturbance burst: NOT recorded at all ---
                    burst_len = int(rng.choice(burst_len_choices))
                    burst_action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    for _ in range(burst_len):
                        obs, r, term, trunc, info = env.step(burst_action)
                        total += float(r)
                        step += 1
                        if term or trunc:
                            break
                    disturbed = True
                    mode_after_burst = "expert_takeover" if rng.random() < 0.5 else "student_continues"
                    stacker.reset()  # frame stack should reflect post-burst reality, not pre-burst frames
                    t_local = 0      # also start a FRESH "episode" boundary for dataset.py's windowing --
                                     # otherwise the frame-stack right after the gap would wrongly mix
                                     # pre-disturbance and post-disturbance frames as if temporally adjacent
                    if term or trunc:
                        break
                    continue  # re-enter the loop fresh with the post-burst state

                # --- normal recording path (before disturbance, or after it) ---
                stack = stacker.push(obs)
                with torch.no_grad():
                    x = torch.from_numpy(stack[None]).float().to(device)
                    student_action = student(x)[0].cpu().numpy()

                obs_buf.append(obs.copy())
                act_buf.append(expert_action.copy())
                seed_buf.append(seed)
                t_buf.append(t_local)
                t_local += 1

                if disturbed and mode_after_burst == "expert_takeover":
                    drive_action = expert_action
                else:
                    drive_action = student_action.astype(np.float32)

                obs, reward, terminated, truncated, info = env.step(drive_action)
                total += float(reward)
                if terminated or truncated:
                    break

            lap = bool(info.get("lap_finished", False))
            tile_frac = raw.tile_visited_count / max(1, len(raw.track))
            ep_stats.append(dict(seed=int(seed), reward=total, frames=step + 1, lap=lap, tile_frac=tile_frac,
                                  disturbed=disturbed, mode_after_burst=mode_after_burst))
            if (i + 1) % log_every == 0 or i == 0:
                dt = time.perf_counter() - t0
                print(f"[{i+1}/{len(seeds)}] seed={seed} reward={total:.1f} frames={step+1} "
                      f"lap={lap} tile_frac={tile_frac:.2f} disturbed={disturbed} mode={mode_after_burst} "
                      f"| {sum(e['frames'] for e in ep_stats)/dt:.1f} fps")
    finally:
        env.close()
    return (
        np.array(obs_buf, dtype=np.uint8), np.array(act_buf, dtype=np.float32),
        np.array(seed_buf, dtype=np.int32), np.array(t_buf, dtype=np.int32), ep_stats,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params-file", type=Path, default=ROOT / "expert" / "best_params.json")
    ap.add_argument("--seeds-file", type=Path, default=ROOT / "common" / "seeds.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rng-seed", type=int, default=3)
    args = ap.parse_args()

    seed_data = json.loads(args.seeds_file.read_text())
    seeds = seed_data["train"][args.start: args.start + args.count]
    if not seeds:
        raise SystemExit("empty seed slice")

    device = torch.device(args.device)
    student = load_student(args.ckpt, device)
    expert_params = load_expert_params(args.params_file)
    rng = np.random.default_rng(args.rng_seed)

    print(f"DAgger round 3 collecting {len(seeds)} episodes (train[{args.start}:{args.start+args.count}]) "
          f"using student={args.ckpt}, recovery-capable expert, disturbance+takeover")
    obs, act, seed_arr, t_arr, ep_stats = collect_round3(seeds, student, device, expert_params, rng)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs, act=act, seed=seed_arr, t=t_arr)

    laps = sum(1 for e in ep_stats if e["lap"])
    n_disturbed = sum(1 for e in ep_stats if e["disturbed"])
    n_takeover = sum(1 for e in ep_stats if e["mode_after_burst"] == "expert_takeover")
    n_student_cont = sum(1 for e in ep_stats if e["mode_after_burst"] == "student_continues")
    rewards = [e["reward"] for e in ep_stats]
    print(f"\nwrote {args.out}: {len(obs)} frames from {len(ep_stats)} episodes")
    print(f"laps completed: {laps}/{len(ep_stats)} ({laps/len(ep_stats)*100:.1f}%)")
    print(f"disturbed episodes: {n_disturbed}/{len(ep_stats)} "
          f"(expert_takeover={n_takeover}, student_continues={n_student_cont})")
    print(f"reward mean={np.mean(rewards):.1f} std={np.std(rewards):.1f}")
    args.out.with_suffix(".stats.json").write_text(json.dumps(ep_stats, indent=2))


if __name__ == "__main__":
    main()
