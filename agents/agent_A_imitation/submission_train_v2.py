"""Training pipeline of the imitation agent. The submitted weights.pt is already trained; nothing here is needed to run agent.py.

    python train.py --smoke            # every stage with a tiny budget, a few minutes, also on a CPU
    python train.py                    # full training (about @HOURS@ h on the hardware in README.md)
    python train.py --from distill     # continue from a stage; an interrupted stage resumes from its last checkpoint

Stages
    teacher1   PPO on simulator state without images: the car learns to finish laps
    teacher2   continues with a price per frame: the car learns to be fast
    teacher3   continues with a higher penalty for a missed tile, long run
    distill    on-line DAgger: the CNN drives and sees pixels only, the teacher labels every state it reaches
    package    the averaged CNN weights as weights_retrained.pt (weights.pt is not overwritten)

The teacher reads the simulator, but only quantities that the image shows as well: the road up to 11 tiles ahead and the values of the indicator bar.
It is not part of the submitted agent. All training uses the `train` tracks in training/common/seeds.json. A new run does not reproduce the
submitted weights bit by bit. One known difference: teacher1 originally ran with stronger random disturbances (random steering and gas for 6-15 frames).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "training"
STAGES = ["teacher1", "teacher2", "teacher3", "distill", "package"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="short test of every stage")
    ap.add_argument("--from", dest="first", choices=STAGES, default=STAGES[0])
    ap.add_argument("--workers", type=int, default=3, help="simulator processes")
    a = ap.parse_args()
    s, tag = a.smoke, "smoke_" if a.smoke else ""
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)

    def run(*cmd) -> None:
        print("\n>>", *cmd, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, cmd)], cwd=CODE, env=env, check=True)

    size = ("--workers", a.workers, "--per-worker", 4 if s else 32, "--steps", 64 if s else 128, "--mb", 256 if s else 3072)
    for stage in STAGES[STAGES.index(a.first):]:
        print(f"\n===== {stage} =====", flush=True)
        if stage == "teacher1":
            run("race.teacher", "--run", tag + "t1", "--total", 4e3 if s else 40e6, "--stop-at", 0 if s else 4.4e6, *size)
        elif stage == "teacher2":
            run("race.teacher", "--run", tag + "t2", "--init", f"runs/race/{tag}t1/best.pt", "--total", 4e3 if s else 6e6, "--frame-cost", 0.04, *size)
        elif stage == "teacher3":
            run("race.teacher", "--run", tag + "t3", "--init", f"runs/race/{tag}t2/best.pt", "--total", 4e3 if s else 30e6, "--frame-cost", 0.04,
                "--miss", 35, *size)
        elif stage == "distill":
            small = ("--per-worker", 2, "--buffer", 4000, "--beta-steps", 50) if s else ()
            run("race.distill", "--run", tag + "d1", "--teacher", f"runs/race/{tag}t3/best.pt", "--hours", 0.02 if s else @DH@, "--workers", a.workers, *small)
        else:
            shutil.copy(CODE / f"runs/race/{tag}d1/final.pt", HERE / f"{tag}weights_retrained.pt")
            print(f"wrote {tag}weights_retrained.pt")


if __name__ == "__main__":
    main()
