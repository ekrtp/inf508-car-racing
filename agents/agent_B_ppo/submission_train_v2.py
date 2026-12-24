"""Training pipeline of the PPO agent. The submitted weights.pt is already trained; nothing here is needed to run agent.py.

    python train.py --smoke            # every stage with a tiny budget, a few minutes on a CPU
    python train.py                    # full training (several hours, NVIDIA GPU recommended)
    python train.py --from stage2      # continue from a stage; an interrupted stage resumes from its last checkpoint

Stages
    stage1    PPO on the environment's reward (plus -20 when the car is stuck for 150 frames), stopped at 1.35 M decisions
    stage2    continues with -10 per skipped road tile and +50 per finished lap, up to 7 M decisions, actor saved every 40 updates
    select    drives every saved actor on the 50 `selection` tracks with agent.py on the CPU; most laps wins, then fewest frames per lap
    stage3    continues the chosen actor for @HOURS@ h: the episode ends at the first skipped tile, a price per frame, a new critic, averaged weights
    package   the averaged actor of stage 3 as weights_retrained.pt (weights.pt is not overwritten)

One decision is held for 2 frames. Training uses the `train` tracks in training/common/seeds.json. The critic also sees simulator state
(speed, position on the track); the actor sees pixels only. A new run does not reproduce the submitted weights bit by bit.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE / "training"
STAGES = ["stage1", "stage2", "select", "stage3", "package"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="short test of every stage")
    ap.add_argument("--from", dest="first", choices=STAGES, default=STAGES[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-envs", type=int, default=3, help="parallel environments")
    a = ap.parse_args()

    tag = "smoke_" if a.smoke else ""
    runs = CODE / "runs/agent_B_ppo"
    s1, s2 = runs / f"{tag}ppo_v2", runs / f"{tag}ppo_v3"
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)

    def run(*cmd) -> None:
        print("\n>>", *cmd, flush=True)
        subprocess.run([sys.executable, *map(str, cmd)], cwd=CODE, env=env, check=True)

    def ppo(name: str, *extra) -> None:
        run("-m", "agents.agent_B_ppo.ppo_train", "--run-name", tag + name, "--num-envs", a.num_envs, "--action-repeat", 2,
            "--device", a.device, *extra)

    # learning-rate decay in stage 1 is planned over 5 M decisions; the run was stopped at 1.35 M
    n = a.num_envs
    for stage in STAGES[STAGES.index(a.first):]:
        print(f"\n===== {stage} =====", flush=True)
        if stage == "stage1":
            if a.smoke:
                ppo("ppo_v2", "--rollout-steps", 128, "--total-steps", 2 * 128 * n, "--eval-every", 2, "--eval-episodes", 1, "--no-goal-shaping")
            else:
                ppo("ppo_v2", "--total-steps", 5_000_000, "--stop-at", 1_350_000, "--eval-every", 50, "--eval-episodes", 10,
                    "--no-goal-shaping")
        elif stage == "stage2":
            init = ("--init-from", s1 / "ckpt.pt")
            if a.smoke:
                ppo("ppo_v3", *init, "--rollout-steps", 128, "--total-steps", 4 * 128 * n, "--eval-every", 2, "--eval-episodes", 1,
                    "--snapshot-every", 1)
            else:
                ppo("ppo_v3", *init, "--rollout-steps", 2048, "--minibatch-size", 512, "--lr", 2.5e-4, "--total-steps", 7_000_000,
                    "--eval-every", 40, "--eval-episodes", 20, "--snapshot-every", 40)
        elif stage == "select":
            scores = []
            for snap in sorted(s2.glob("snap_u*.pt")):
                folder, out = s2 / "eval" / snap.stem, s2 / "eval" / f"{snap.stem}.csv"
                folder.mkdir(parents=True, exist_ok=True)
                for f in ("agent.py", "config.json"):
                    shutil.copy(HERE / f, folder / f)
                torch.save(torch.load(snap, map_location="cpu")["actor"], folder / "weights.pt")
                run("common/eval_harness.py", "--agent", folder, "--seeds", "selection", "--out", out,
                    *(("--episodes", 1, "--max-steps", 100) if a.smoke else ()))
                with open(out) as f:
                    laps = [int(r["frames"]) for r in csv.DictReader(f) if r["lap_finished"] == "True"]
                scores.append((-len(laps), sum(laps) / len(laps) if laps else float("inf"), snap.stem))
            best = min(scores)
            shutil.copy(s2 / "eval" / best[2] / "weights.pt", s2 / "selected.pt")
            print(f"selected {best[2]}: {-best[0]} laps")
        elif stage == "stage3":
            small = ("--per-worker", 1, "--steps", 32, "--mb", 16, "--warmup", 1) if a.smoke else ()
            run("-m", "race.pixel_ppo", "--run", tag + "p3", "--init", s2 / "selected.pt", "--hours", 0.02 if a.smoke else @HOURS@, "--workers", a.num_envs,
                "--frame-cost", @COST@, "--miss", @MISS@, *small)
        else:
            out = HERE / f"{tag}weights_retrained.pt"
            torch.save(torch.load(CODE / f"runs/race/{tag}p3/final.pt", map_location="cpu")["actor"], out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
