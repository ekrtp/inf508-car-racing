"""Training pipeline of the imitation agent. The submitted weights.pt is already trained; nothing here is needed to run agent.py.

    python train.py --smoke            # whole pipeline on a few short episodes, a few minutes on a CPU
    python train.py                    # full training (several hours, NVIDIA GPU recommended)
    python train.py --from bc_v3       # continue from a stage; finished shards and epochs are reused

Stages
    expert_data  300 episodes driven by a privileged expert controller (reads the simulator state, gains tuned with CMA-ES)
    bc_v1        behavior cloning on the expert data
    dagger1      bc_v1 drives 100 new tracks, the expert labels every frame
    bc_v2        trained from scratch on expert data + round 1                     -> network 1
    dagger2      bc_v2 drives 100 new tracks, the expert labels every frame
    bc_v3        trained from scratch on expert data + rounds 1-2                  -> network 2
    dagger3      bc_v2 drives 100 new tracks and is pushed off its line once per episode; expert with recovery mode
    bc_v4        trained from scratch on expert data + rounds 1-3, without the off-road frames of rounds 1-2 -> network 3
    package      the three networks in one file, weights_retrained.pt (weights.pt is not overwritten)

All data come from the `train` tracks in training/common/seeds.json. A new run does not reproduce the submitted weights bit by bit.
One known difference: bc_v2 and bc_v3 were trained with a per-frame validation split, this code holds out whole episodes.
Expert tuning is a separate step; its result ships as training/expert/best_params.json:
    python training/expert/tune_expert.py --generations 40 --popsize 12
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE / "training"
STAGES = ["expert_data", "bc_v1", "dagger1", "bc_v2", "dagger2", "bc_v3", "dagger3", "bc_v4", "package"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="short test of every stage")
    ap.add_argument("--from", dest="first", choices=STAGES, default=STAGES[0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=3, help="processes for collecting the expert data")
    a = ap.parse_args()

    tag, data = ("smoke_", "data_smoke") if a.smoke else ("", "data")
    episodes, shard, rnd, steps = (3, 1, 3, 200) if a.smoke else (300, 25, 100, 1000)
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy", "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)

    def run(*cmd) -> None:
        print("\n>>", *cmd, flush=True)
        subprocess.run([sys.executable, *map(str, cmd)], cwd=CODE, env=env, check=True)

    def ckpt(name: str, file: str = "ckpt.pt") -> str:
        return f"runs/agent_A_bc/{tag}{name}/{file}"

    def bc(name: str, rounds: int, epochs: int, *extra) -> None:
        globs = [f"{data}/expert_bc/shard_*.npz"] + [f"{data}/dagger_round{r}/shard_*.npz" for r in range(1, rounds + 1)]
        run("-m", "agents.agent_A_imitation.train_bc", "--data-glob", *globs, "--run-name", tag + name, "--epochs",
            1 if a.smoke else epochs, "--num-workers", 0, "--device", a.device, *extra)

    def dagger(module: str, r: int, student: str, start: int, *extra) -> None:
        run("-m", f"agents.agent_A_imitation.{module}", "--ckpt", ckpt(student), "--start", start, "--count", rnd, "--max-steps", steps,
            "--out", f"{data}/dagger_round{r}/shard_0.npz", *extra)

    constant = ("--lr-schedule", "constant", "--early-stop-patience", 0)
    for stage in STAGES[STAGES.index(a.first):]:
        print(f"\n===== {stage} =====", flush=True)
        if stage == "expert_data":
            run("expert/run_collection.py", "--total-episodes", episodes, "--shard-size", shard, "--workers", a.workers, "--max-steps", steps,
                "--out-dir", CODE / data / "expert_bc", "--no-recovery")
        elif stage == "bc_v1":
            bc("bc_v1", 0, 30, *constant)
        elif stage == "dagger1":
            dagger("dagger_collect", 1, "bc_v1", 300, "--no-recovery")
        elif stage == "bc_v2":
            bc("bc_v2", 1, 15, *constant)
        elif stage == "dagger2":
            dagger("dagger_collect", 2, "bc_v2", 400, "--no-recovery")
        elif stage == "bc_v3":
            bc("bc_v3", 2, 15, *constant)
        elif stage == "dagger3":
            dagger("dagger_collect_v3", 3, "bc_v2", 500)
        elif stage == "bc_v4":
            run("expert/flag_stale_labels.py", "--data-dir", data)
            bc("bc_v4", 3, 40, "--lr-schedule", "cosine", "--early-stop-patience", 6)
        else:
            files = [ckpt("bc_v2"), ckpt("bc_v3"), ckpt("bc_v4", "best.pt")]
            out = HERE / f"{tag}weights_retrained.pt"
            torch.save({"models": [torch.load(CODE / f, map_location="cpu")["model"] for f in files]}, out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
