"""Forensic replay of bc_v2's two selection-seed failures (seeds 515761573
and 75074870): find the exact frame where track progress (tile_visited_count)
stops advancing, and diagnose WHY using privileged env state (car velocity,
angular velocity, wheel/grass contact, heading vs track direction) -- this
is diagnostic-only, never part of any agent's predict(), run once after the
fact to understand a failure, not during training or inference.

Saves evidence frames (observation PNGs) around the stall point to
results/evidence/<seed>/.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import gymnasium as gym
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission" / "Group_XX" / "Imitation_CNN"))

import importlib.util
spec = importlib.util.spec_from_file_location(
    "bc_v2_agent", ROOT / "submission" / "Group_XX" / "Imitation_CNN" / "agent.py")
agent_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_module)


def wrap_to_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def replay(seed, max_steps=1000, evidence_dir=None):
    env = gym.make("CarRacing-v3", continuous=True, domain_randomize=False)
    agent = agent_module.Agent()
    agent.reset(seed)
    obs, info = env.reset(seed=seed)
    raw = env.unwrapped

    track_xy = np.array([(t[2], t[3]) for t in raw.track], dtype=np.float64)
    track_beta = np.array([t[1] for t in raw.track], dtype=np.float64)
    n_track = len(raw.track)

    log = []
    last_tile_count = raw.tile_visited_count
    last_tile_change_step = 0
    obs_history = {}

    for step in range(1, max_steps + 1):
        action = np.asarray(agent.predict(obs), dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

        pos = np.array(raw.car.hull.position, dtype=np.float64)
        angle = float(raw.car.hull.angle)
        vel = np.array(raw.car.hull.linearVelocity, dtype=np.float64)
        speed = float(np.linalg.norm(vel))
        ang_vel = float(raw.car.hull.angularVelocity)
        wheel_omega = [float(w.omega) for w in raw.car.wheels]
        on_grass = [len(w.tiles) == 0 for w in raw.car.wheels]
        n_on_grass = sum(on_grass)

        d2 = np.sum((track_xy - pos) ** 2, axis=1)
        idx = int(np.argmin(d2))
        lateral_offset = float(np.sqrt(d2[idx]))
        heading_err = float(wrap_to_pi(track_beta[idx] - angle))

        tile_count = raw.tile_visited_count
        if tile_count != last_tile_count:
            last_tile_change_step = step
            last_tile_count = tile_count

        log.append(dict(
            step=step, tile_count=tile_count, tile_frac=tile_count / n_track,
            nearest_idx=idx, pos_x=pos[0], pos_y=pos[1], speed=speed, ang_vel=ang_vel,
            wheel_omega_mean=float(np.mean(wheel_omega)), n_wheels_on_grass=n_on_grass,
            lateral_offset=lateral_offset, heading_err_deg=np.degrees(heading_err),
            steer=float(action[0]), gas=float(action[1]), brake=float(action[2]),
        ))

        # keep a sparse set of frames as evidence candidates
        if evidence_dir is not None and step % 1 == 0:
            obs_history[step] = obs.copy()

        if terminated or truncated:
            break

    env.close()
    stall_gap = step - last_tile_change_step
    print(f"seed={seed}: ended at step={step}, tile_frac={last_tile_count/n_track:.3f}, "
          f"last tile gained at step={last_tile_change_step} (stalled for {stall_gap} steps before end), "
          f"terminated={terminated} truncated={truncated}")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        # save frames bracketing the stall: last_tile_change_step-10 .. +40, and a few near the very end
        candidates = sorted(set(
            list(range(max(1, last_tile_change_step - 10), min(step, last_tile_change_step + 60), 2)) +
            list(range(max(1, step - 20), step + 1, 2))
        ))
        for s in candidates:
            if s in obs_history:
                Image.fromarray(obs_history[s]).resize((288, 288), Image.NEAREST).save(
                    evidence_dir / f"frame_{s:04d}.png")
        print(f"  saved {len(candidates)} evidence frames to {evidence_dir}")

    return log, last_tile_change_step, step


if __name__ == "__main__":
    out_dir = ROOT / "results" / "evidence"
    seeds = [515761573, 75074870]
    all_results = {}
    for seed in seeds:
        log, stall_step, end_step = replay(seed, evidence_dir=out_dir / str(seed))
        all_results[seed] = dict(stall_step=stall_step, end_step=end_step, log=log)
        # print a window of the log around the stall for close inspection
        print(f"\n--- seed {seed}: telemetry around stall (step {stall_step}) ---")
        for row in log:
            if stall_step - 5 <= row["step"] <= stall_step + 30:
                print(f"  step={row['step']:4d} tile={row['tile_count']:3d} speed={row['speed']:5.2f} "
                      f"ang_vel={row['ang_vel']:6.2f} grass_wheels={row['n_wheels_on_grass']} "
                      f"lat_off={row['lateral_offset']:5.2f} head_err={row['heading_err_deg']:7.1f} "
                      f"steer={row['steer']:5.2f} gas={row['gas']:4.2f} brake={row['brake']:4.2f}")
        print(f"\n--- seed {seed}: telemetry at episode end (step {end_step}) ---")
        for row in log:
            if row["step"] >= end_step - 15:
                print(f"  step={row['step']:4d} tile={row['tile_count']:3d} speed={row['speed']:5.2f} "
                      f"ang_vel={row['ang_vel']:6.2f} grass_wheels={row['n_wheels_on_grass']} "
                      f"lat_off={row['lateral_offset']:5.2f} head_err={row['heading_err_deg']:7.1f} "
                      f"steer={row['steer']:5.2f} gas={row['gas']:4.2f} brake={row['brake']:4.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(
        {str(s): {"stall_step": r["stall_step"], "end_step": r["end_step"]} for s, r in all_results.items()},
        indent=2))
