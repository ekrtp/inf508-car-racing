"""Training pipeline of the PPO agent. The submitted weights.pt is already trained; nothing here is needed to run agent.py.

    python train.py --smoke            # the whole pipeline with a tiny budget, a few minutes, also on a CPU
    python train.py                    # full training (@HOURS@ h on the hardware in README.md); an interrupted run resumes from its last checkpoint

Stages
    ppo        PPO from pixels, from scratch. Phase 1 pays for road tiles and finished laps. When 90 % of the undisturbed laps are finished, phase 2 adds a price
               per frame and a higher penalty for a missed tile. The episode ends at the first missed tile.
    package    the averaged actor weights as weights_retrained.pt (weights.pt is not overwritten)

The critic and an auxiliary loss on the actor's features use simulator state during training; the submitted actor sees pixels only.
The averaged weights were saved every 100 updates. For the submission we drove the last four of them on 200 `train` tracks and took the best.
All training uses the `train` tracks in training/common/seeds.json. A new run does not reproduce the submitted weights bit by bit.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE / "training"
STAGES = ["ppo", "package"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="short test of every stage")
    ap.add_argument("--from", dest="first", choices=STAGES, default=STAGES[0])
    ap.add_argument("--num-envs", type=int, default=3, help="simulator processes")
    a = ap.parse_args()
    tag = "smoke_" if a.smoke else ""
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)
    for stage in STAGES[STAGES.index(a.first):]:
        print(f"\n===== {stage} =====", flush=True)
        if stage == "ppo":
            small = ("--per-worker", 2, "--steps", 32, "--mb", 32) if a.smoke else ()
            cmd = ("race.pixel_ppo2", "--run", tag + "ppo", "--hours", 0.02 if a.smoke else @HOURS@, "--workers", a.num_envs, *small)
            print(">>", *cmd, flush=True)
            subprocess.run([sys.executable, "-m", *map(str, cmd)], cwd=CODE, env=env, check=True)
        else:
            c = torch.load(CODE / f"runs/race/{tag}ppo/final.pt", map_location="cpu")
            torch.save({"net": {k: v for k, v in c["net"].items() if not k.startswith("aux.")}}, HERE / f"{tag}weights_retrained.pt")
            print(f"wrote {tag}weights_retrained.pt")


if __name__ == "__main__":
    main()
