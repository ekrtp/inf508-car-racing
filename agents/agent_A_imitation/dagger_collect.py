"""DAgger data collection: roll out the CURRENT student CNN (not the expert)
to visit the states ITS OWN policy actually reaches, and at every visited
state query the privileged expert for the action it would have taken from
there -- that relabeled (observation, expert_action) pair is what gets added
to the training set. The env is advanced using the STUDENT's action (so the
rollout follows the student's own distribution, which is the entire point of
DAgger: plain behavior cloning only ever sees expert-distribution states, and
drifts the first time the student makes a small mistake the expert never
would have, landing in a state it's never been trained on).

The expert is queried for its opinion WITHOUT acting -- it reads env
internals purely to compute what it would do from the current state, exactly
as it already does for initial data collection; this is still "privileged,
data-generation only," never part of a submitted agent.

Usage:
    python -m agents.agent_A_imitation.dagger_collect --ckpt runs/agent_A_bc/bc_v1/ckpt.pt \
        --start 0 --count 50 --out data/dagger_round1/shard_0.npz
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
    if not params_file.exists():
        return ExpertParams()
    data = json.loads(params_file.read_text())
    return ExpertParams(**data["params"])


def collect_round(seeds, student, device, expert_params, max_steps=1000, log_every=5):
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
            step = 0
            for step in range(max_steps):
                # expert's opinion on the CURRENT (student-visited) state --
                # relabel target, does not drive the env.
                expert_action = expert.act(raw)

                stack = stacker.push(obs)
                with torch.no_grad():
                    x = torch.from_numpy(stack[None]).float().to(device)
                    student_action = student(x)[0].cpu().numpy()

                obs_buf.append(obs.copy())
                act_buf.append(expert_action.copy())  # DAgger label = expert's opinion
                seed_buf.append(seed)
                t_buf.append(step)

                # advance the env with the STUDENT's action (visits the
                # student's OWN distribution, the entire point of DAgger)
                obs, reward, terminated, truncated, info = env.step(student_action.astype(np.float32))
                total += float(reward)
                if terminated or truncated:
                    break
            lap = bool(info.get("lap_finished", False))
            tile_frac = raw.tile_visited_count / max(1, len(raw.track))
            ep_stats.append(dict(seed=int(seed), reward=total, frames=step + 1, lap=lap, tile_frac=tile_frac))
            if (i + 1) % log_every == 0 or i == 0:
                dt = time.perf_counter() - t0
                print(f"[{i+1}/{len(seeds)}] seed={seed} reward={total:.1f} frames={step+1} "
                      f"lap={lap} tile_frac={tile_frac:.2f} | {sum(e['frames'] for e in ep_stats)/dt:.1f} fps")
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
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--params-file", type=Path, default=ROOT / "expert" / "best_params.json")
    ap.add_argument("--seeds-file", type=Path, default=ROOT / "common" / "seeds.json")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    seed_data = json.loads(args.seeds_file.read_text())
    seeds = seed_data["train"][args.start: args.start + args.count]
    if not seeds:
        raise SystemExit("empty seed slice")

    device = torch.device(args.device)
    student = load_student(args.ckpt, device)
    expert_params = load_expert_params(args.params_file)

    print(f"DAgger round collecting {len(seeds)} episodes (train[{args.start}:{args.start+args.count}]) "
          f"using student={args.ckpt}")
    obs, act, seed_arr, t_arr, ep_stats = collect_round(seeds, student, device, expert_params, args.max_steps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs, act=act, seed=seed_arr, t=t_arr)

    laps = sum(1 for e in ep_stats if e["lap"])
    rewards = [e["reward"] for e in ep_stats]
    print(f"\nwrote {args.out}: {len(obs)} frames from {len(ep_stats)} episodes")
    print(f"student laps completed: {laps}/{len(ep_stats)} ({laps/len(ep_stats)*100:.1f}%) "
          f"-- this is the STUDENT driving, so it's informative about where it still fails")
    print(f"student reward mean={np.mean(rewards):.1f} std={np.std(rewards):.1f}")
    args.out.with_suffix(".stats.json").write_text(json.dumps(ep_stats, indent=2))


if __name__ == "__main__":
    main()
