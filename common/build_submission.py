"""Build submission/Group_winnersHaveMoreTokens/ from the sources and the chosen checkpoints. Run it again after every change.

    python common/build_submission.py --ppo runs/eval_tmp/ppo_v3_u519/weights.pt
    python common/build_submission.py --ppo ... --zip       # also writes submission/Group_winnersHaveMoreTokens.zip

The agent folders are generated: edit the templates in agents/ and docs in common/submission_docs/, not the copies.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
GROUP = "Group_winnersHaveMoreTokens"
OUT = ROOT / "submission" / GROUP
A, B = "agents/agent_A_imitation", "agents/agent_B_ppo"
COMMON = ["common/seeds.json", "common/eval_harness.py", "common/fast_car_racing.py"]
CODE = {
    "Imitation_CNN": COMMON + [f"{A}/{f}.py" for f in ("model", "dataset", "train_bc", "dagger_collect", "dagger_collect_v3")]
    + [f"expert/{f}.py" for f in ("expert_controller", "tune_expert", "collect_data", "run_collection", "flag_stale_labels")],
    "PPO_Beta": COMMON + ["common/fast_render.py", "common/gpu_guard.py", f"{A}/model.py"]
    + [f"{B}/{f}.py" for f in ("model", "env_wrapper", "ppo_train")],
}


def text(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", type=Path, required=True, help="PPO checkpoint: a state dict or a dict with 'actor'")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()

    for name, files in CODE.items():
        d = OUT / name
        if d.exists():
            shutil.rmtree(d)
        for f in files:
            text(ROOT / f, d / "training" / f)
        for f in files:  # package markers
            if f.startswith("agents/"):
                for p in (d / "training/agents", (d / "training" / f).parent):
                    (p / "__init__.py").touch()
        for f in ("README.md", "requirements.txt", "requirements-train.txt"):
            text(ROOT / "common/submission_docs" / name / f, d / f)

    d = OUT / "Imitation_CNN"
    text(ROOT / A / "agent_ensemble_template.py", d / "agent.py")
    text(ROOT / A / "submission_train.py", d / "train.py")
    params = json.loads((ROOT / "expert/best_params.json").read_text())["params"]
    (d / "training/expert/best_params.json").write_text(json.dumps({"params": params}, indent=2))
    bc = ROOT / "runs/agent_A_bc"
    models = [torch.load(bc / p, map_location="cpu")["model"] for p in ("bc_v2/ckpt.pt", "bc_v3/ckpt.pt", "bc_v4/best.pt")]
    torch.save({"models": models}, d / "weights.pt")

    d = OUT / "PPO_Beta"
    text(ROOT / B / "agent_template.py", d / "agent.py")
    text(ROOT / B / "submission_train.py", d / "train.py")
    (d / "config.json").write_text(json.dumps({"action_repeat": 2}))
    c = torch.load(a.ppo, map_location="cpu")
    torch.save(c.get("actor", c), d / "weights.pt")

    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.stat().st_size > 1e6:
            print(p.relative_to(OUT).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    if a.zip:
        if not (OUT / "report.pdf").exists():
            raise SystemExit("report.pdf is missing")
        z = OUT.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in sorted(OUT.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    f.write(p, Path(GROUP) / p.relative_to(OUT))
        print(z, z.stat().st_size)


if __name__ == "__main__":
    main()
