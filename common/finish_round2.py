"""Finish round 2 without supervision: choose the PPO agent, check, freeze, one run on test2, report, zip, push. Log: runs/race/finish.log.

Started by runs/chain7.sh when p4 has been screened. Can be repeated: the test run is skipped when it is complete and refused when it was interrupted.
Stops with "NEEDS ATTENTION" instead of guessing.
"""
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R2, PY = ROOT / "results/round2", sys.executable
GROUP = "Group_winnersHaveMoreTokens"
D1 = "runs/race/d1/snap_014.pt"
notes: list[str] = []


def say(*a) -> None:
    print(dt.datetime.now().strftime("%d.%m %H:%M:%S"), *a, flush=True)


def sh(*c, check: bool = True, timeout: int | None = None) -> int:
    say(">>", *c)
    r = subprocess.run([str(x) for x in c], cwd=ROOT, timeout=timeout).returncode
    if check and r:
        raise RuntimeError(f"{c} returned {r}")
    return r


def edit(p: Path, f) -> None:
    s = p.read_bytes().decode("utf-8").replace("\r\n", "\n")
    p.write_bytes(f(s).encode("utf-8"))


def commit(msg: str) -> None:
    sh("git", "add", "-A")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode:
        sh("git", "commit", "-qm", msg)
    for _ in range(3):
        if sh("git", "push", "-q", check=False, timeout=180) == 0:
            return
    notes.append("git push failed; the commits are local")


def result(p: Path) -> tuple[int, int, float]:
    with open(p) as f:
        r = list(csv.DictReader(f))
    fr = [int(x["frames"]) for x in r if x["lap_finished"] == "True"]
    return len(fr), len(r), sum(fr) / max(1, len(fr))


def sha(b: bytes, pt: bool) -> str:
    return hashlib.sha256(b if pt else b.replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    (l4, n, f4), (l3, _, f3) = result(R2 / "p4_selection2.csv"), result(R2 / "p3_selection2.csv")
    say(f"selection2: p4 {l4}/{n} at {f4:.1f}, p3 {l3}/{n} at {f3:.1f}")
    goal = l4 >= 0.98 * n and f4 < 635.4
    if not (goal or l4 > l3 or (l4 == l3 and f4 < f3)):
        raise RuntimeError("p4 does not replace p3; package p3 with the report text of commit e4bc36a")
    ck = json.loads((R2 / "p4_choice.json").read_text())["checkpoint"]
    with open(ROOT / "runs/race/p4/log.csv") as f:
        last = int(list(csv.DictReader(f))[-1]["update"])
    m = re.search(r"snap_(\d+)", ck)
    sub = json.loads((R2 / "submission.json").read_text())
    sub["ppo"] = {"run": "p4", "checkpoint": ck, "update": int(m.group(1)) if m else last}
    (R2 / "submission.json").write_text(json.dumps(sub, indent=2) + "\n")
    sh(PY, "common/collect_timings_v2.py")
    build = (PY, "common/build_submission_v2.py", "--imitation", D1, "--ppo", ck)
    freeze = R2 / "test2_freeze.json"
    if not freeze.exists():
        for k in (1, 2):
            sh(*build, "--out", "submission/candidate")
            shutil.rmtree(R2 / "linux", ignore_errors=True)
            sh(os.environ["BASH_EXE"], "runs/check_candidate.sh", check=False, timeout=5400)
            ok = [p for d, g in ((R2, "validate_windows_*.txt"), (R2 / "linux", "validate_*.txt")) for p in d.glob(g) if "PASS" in p.read_text(errors="replace")]
            smoke = [p for d, g in ((R2, "train_smoke_windows_*.txt"), (R2 / "linux", "train_smoke_*.txt")) for p in d.glob(g)
                     if "wrote" in p.read_text(errors="replace").splitlines()[-1]]
            say(f"check {k}: validate PASS {len(ok)}/4, smoke {len(smoke)}/4")
            if len(ok) == len(smoke) == 4:
                break
        if len(ok) < 4:
            log = (ROOT / "runs/docker_check.log").read_text(errors="replace")
            if log.count("PASS: agent") < 2 or len(list(R2.glob("validate_windows_*.txt"))) < 2:
                raise RuntimeError("validate.py did not pass everywhere")
            notes.append("Linux files incomplete, but runs/docker_check.log shows PASS for both agents")
        if len(smoke) < 4:
            notes.append(f"train.py --smoke finished only {len(smoke)} of 4 times, see results/round2/train_smoke_* and runs/docker_check.log")
        sh(*build)
        commit("Round 2 freeze: distilled Imitation_CNN and PPO_Beta trained from scratch")
        sh(PY, "common/final_test.py", "--frozen", "--round2")
    if "finished" not in json.loads(freeze.read_text()):
        raise RuntimeError("the test2 run was interrupted; do not repeat it without a decision")
    sh("uv", "run", "--no-project", "--python", "3.12", "--with", "matplotlib", "--with", "numpy", "python", "report/make_report_v2.py", "--final")
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.check_output(["pdfinfo", str(ROOT / f"submission/{GROUP}/report.pdf")], text=True)).group(1))
    if pages > 2:
        notes.append(f"the report has {pages} pages, 2 are allowed")
    sh(*build, "--zip")
    z = zipfile.ZipFile(ROOT / f"submission/{GROUP}.zip")
    for a, h in json.loads(freeze.read_text())["sha256"].items():
        for name, v in h.items():
            if sha(z.read(f"{GROUP}/{a}/{name}"), name.endswith(".pt")) != v:
                raise RuntimeError(f"{a}/{name} in the zip differs from the tested file")
    (li, ni, fi), (lp, np_, fp) = result(R2 / "test2_Imitation_CNN.csv"), result(R2 / "test2_PPO_Beta.csv")
    head = f"""**ROUND 2 DONE ({dt.datetime.now():%d.%m.%Y %H:%M}, by common/finish_round2.py without supervision).** Ready for submission; a person should read the report once.

- **Hand in:** `submission/{GROUP}.zip` (not in git). v1 stays in `submission/v1/` and tag `v1-teslim`.
- **test2 (100 new tracks, once):** Imitation_CNN {li}/{ni} laps at {fi:.1f} frames, PPO_Beta {lp}/{np_} at {fp:.1f}. Do not run it again.
- **selection2:** Imitation_CNN 200/200 at 620.3, PPO_Beta {l4}/{n} at {f4:.1f} (`{ck}`).
- **Open:** names of members 2 and 3 in `report/report_v2.tex` (author line); then `report/make_report_v2.py --final` and
  `common/build_submission_v2.py --imitation {D1} --ppo {ck} --zip`.
- **Problems:** {'; '.join(notes) or 'none'}.

"""
    edit(ROOT / "STATE.md", lambda s: re.sub(r"^\*\*ENGEL:.*\n\n?", "", s, flags=re.M).replace("**ROUND 2 IS RUNNING", head + "---- history of round 2 ----\n**ROUND 2 WAS RUNNING", 1))
    edit(ROOT / "EXPERIMENTS.md", lambda s: s.rstrip() + f"""

### p4 result and final test of round 2 ({dt.datetime.now():%Y-%m-%d %H:%M}, written by common/finish_round2.py)

| agent | selection2 (200) | test2 (100, once) |
|---|---|---|
| Imitation_CNN (d1) | 200/200 at 620.3 | {li}/{ni} at {fi:.1f} |
| PPO_Beta (p4, {Path(ck).stem}) | {l4}/{n} at {f4:.1f} | {lp}/{np_} at {fp:.1f} |

R4 {'confirmed: the goal (196/200 below 635.4 frames) is met' if goal else 'only partly confirmed: better than p3 (' + f'{l3}/{n} at {f3:.1f}' + '), goal of 196/200 below 635.4 frames missed'}.
""")
    commit("Round 2 finished: test2 run, report, zip, STATE")
    say("notes:", notes or "none")
    say("FINISH DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        say("NEEDS ATTENTION:", e)
        edit(ROOT / "STATE.md", lambda s: s.replace("**ROUND 2 IS RUNNING", f"**ENGEL: finish_round2.py durdu ({dt.datetime.now():%d.%m %H:%M}): {str(e)[:300]}. Log: runs/race/finish.log**\n\n**ROUND 2 IS RUNNING", 1))
        commit("Round 2: automatic finish stopped, see STATE")
        raise SystemExit(1)
