"""Build the hand-in folder of round 2. Every agent is either the frozen v1 folder or a new one.

    python common/build_submission_v2.py --imitation runs/race/d1/final.pt --ppo v1 [--out runs/candidate] [--zip]

v1 folders come from the git tag v1-teslim (extracted to runs/v1). Texts and train.py templates: agents/, common/submission_docs/.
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
V1 = ROOT / "runs/v1/submission" / GROUP
RACE = [f"race/{f}.py" for f in ("__init__", "env", "render", "vec", "teacher", "student")]
COMMON = ["common/seeds.json", "common/eval_harness.py", "common/fast_car_racing.py"]


def text(src: Path, dst: Path, rep: dict | None = None) -> None:
    s = src.read_text(encoding="utf-8")
    for k, v in (rep or {}).items():
        assert k in s, (src, k)
        s = s.replace(k, str(v))
    assert "@" not in s.replace("@torch", "").replace(") @ rot", "").replace("t @ rot", ""), f"unfilled placeholder in {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(s, encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imitation", required=True, help="v1, or a checkpoint of race/distill.py")
    ap.add_argument("--ppo", required=True, help="v1, or a checkpoint of race/pixel_ppo.py or race/pixel_ppo2.py")
    ap.add_argument("--out", type=Path, default=ROOT / "submission" / GROUP)
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    fill = json.loads((ROOT / "results/round2/build.json").read_text())  # settings of the submitted runs, for the train.py templates
    for name, w in (("Imitation_CNN", a.imitation), ("PPO_Beta", a.ppo)):
        d = a.out / name
        if d.exists():
            shutil.rmtree(d)
        if w == "v1":
            shutil.copytree(V1 / name, d, ignore=shutil.ignore_patterns("__pycache__"))
            continue
        c = torch.load(w, map_location="cpu")
        scratch = name == "PPO_Beta" and "net" in c  # race/pixel_ppo2.py; otherwise stage 3 of the first version
        docs = ROOT / "common/submission_docs" / f"{name}_{'v3' if scratch else 'v2'}"
        for f in ("README.md", "requirements.txt", "requirements-train.txt"):
            text(docs / f, d / f)
        if name == "Imitation_CNN":
            files = COMMON + RACE + ["race/distill.py"]
            text(ROOT / "agents/agent_A_imitation/agent_v2_template.py", d / "agent.py")
            text(ROOT / "agents/agent_A_imitation/submission_train_v2.py", d / "train.py", fill["imitation"])
            torch.save({"net": {k: v for k, v in c["net"].items() if not k.startswith("aux.")}, "width": c.get("width", 1)}, d / "weights.pt")
        elif scratch:
            files = COMMON + RACE + ["race/pixel_ppo2.py"]
            text(ROOT / "agents/agent_B_ppo/agent_v2_template.py", d / "agent.py")
            text(ROOT / "agents/agent_B_ppo/submission_train_v3.py", d / "train.py", fill["ppo_scratch"])
            torch.save({"net": {k: v for k, v in c["net"].items() if not k.startswith("aux.")}}, d / "weights.pt")
        else:  # stages 1 and 2 are the v1 code, stage 3 is new
            shutil.copytree(V1 / name / "training", d / "training", ignore=shutil.ignore_patterns("__pycache__"))
            files = COMMON + RACE + ["race/pixel_ppo.py"]
            text(ROOT / "agents/agent_B_ppo/agent_template.py", d / "agent.py")
            text(ROOT / "agents/agent_B_ppo/submission_train_v2.py", d / "train.py", fill["ppo"])
            (d / "config.json").write_text(json.dumps({"action_repeat": 2}))
            torch.save(c.get("actor", c), d / "weights.pt")
        for f in files:
            text(ROOT / f, d / "training" / f)
    for p in sorted(a.out.rglob("weights.pt")):
        print(p.relative_to(a.out).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    if a.zip:
        if not (a.out / "report.pdf").exists():
            raise SystemExit("report.pdf is missing")
        z = a.out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in sorted(a.out.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    f.write(p, Path(GROUP) / p.relative_to(a.out))
        print(z, z.stat().st_size)


if __name__ == "__main__":
    main()
