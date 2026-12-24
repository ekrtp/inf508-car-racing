"""Build report.pdf from measured files only: every number in report.tex is a macro written here.

    uv run --no-project --with matplotlib --with numpy python report/make_report.py

Inputs: results/*.csv, results/timings.json, results/training_curves/*.csv, results/submission.json (which PPO update is submitted).
Numbers of the test tracks print as "TBD" until both test CSVs exist.
"""
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, GEN = ROOT / "results", HERE / "generated"
OUT = ROOT / "submission/Group_winnersHaveMoreTokens/report.pdf"
BS = chr(92)
macros: dict[str, str] = {}


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lap(r: dict) -> bool:
    return r["lap_finished"] == "True"


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / (1 + z * z / n), 100 * (c + h) / (1 + z * z / n)


def hm(s: float) -> str:
    return f"{s / 3600:.1f}{BS},h" if s >= 3600 else f"{s / 60:.0f}{BS},min"


FIELDS = ("Laps", "N", "Ci", "Tiles", "Reward", "Std", "Median", "Min", "Frames", "Ms", "MsP")


def table(prefix: str, p: Path) -> list[dict] | None:
    if not p.exists():
        macros.update({prefix + f: "TBD" for f in FIELDS})
        return None
    r = rows(p)
    k, n = sum(map(lap, r)), len(r)
    w = np.array([float(x["reward"]) for x in r])
    lo, hi = wilson(k, n)
    macros.update({prefix + f: v for f, v in zip(FIELDS, (
        str(k), str(n), f"{lo:.0f}--{hi:.0f}", f"{100 * np.mean([float(x['tile_frac']) for x in r]):.1f}", f"{w.mean():.1f}", f"{w.std():.1f}",
        f"{np.median(w):.1f}", f"{w.min():.1f}", f"{np.mean([int(x['frames']) for x in r if lap(x)]):.0f}",
        f"{np.mean([float(x.get('predict_ms_mean', 'nan')) for x in r]):.2f}", f"{np.mean([float(x.get('predict_ms_p95', 'nan')) for x in r]):.2f}"))})
    return r


def paired(prefix: str, a: list[dict] | None, b: list[dict] | None) -> None:
    names = ("OnlyIm", "OnlyPpo", "McN", "Both", "FrameGap")
    if not (a and b):
        macros.update({prefix + f: "TBD" for f in names})
        return
    x, y = {r["seed"]: r for r in a}, {r["seed"]: r for r in b}
    assert x.keys() == y.keys(), "the agents were not measured on the same tracks"
    i, j = sum(lap(x[s]) and not lap(y[s]) for s in x), sum(lap(y[s]) and not lap(x[s]) for s in x)
    n = i + j
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(i, j) + 1)) / 2 ** n) if n else 1.0
    both = [int(x[s]["frames"]) - int(y[s]["frames"]) for s in x if lap(x[s]) and lap(y[s])]
    macros.update(dict(zip((prefix + f for f in names), (str(i), str(j), f"{p:.3f}" if p >= 0.001 else "<0.001", str(len(both)), f"{np.mean(both):.0f}"))))


def figure(sub: dict) -> None:
    c = RES / "training_curves"
    f, ax = plt.subplots(1, 3, figsize=(7.1, 1.75))
    for v, col, name in ((1, "#9ecae1", "cloning only"), (2, "#4292c6", "+ round 1"), (3, "#08519c", "+ rounds 1-2"), (4, "#d94801", "+ rounds 1-3")):
        q = rows(c / f"bc_v{v}.csv")
        ax[0].plot([int(r["epoch"]) + 1 for r in q], [float(r["val_loss"]) for r in q], color=col, lw=1, label=name)
    ax[0].set(xlabel="epoch", ylabel="validation loss (MSE)", title="(a) Imitation: validation loss", ylim=(0, None))
    ax[0].legend(frameon=False, fontsize=6)
    a, b = rows(c / "ppo_v2.csv"), rows(c / "ppo_v3.csv")
    for q, col, name in ((a, "#74c476", "stage 1"), (b, "#006d2c", "stage 2")):
        ax[1].plot([int(r["global_step"]) / 1e6 for r in q], [float(r["mean_train_ep_reward"]) for r in q], color=col, lw=0.7, label=name)
    ax[1].set(xlabel="decisions (million)", ylabel="training episode reward", title="(b) PPO: training reward")
    ax[1].legend(frameon=False, fontsize=6, loc="lower right")
    snaps = []
    for p in RES.glob("agent_B_ppo_v3_u*_selection50.csv"):
        u = int(p.name.split("_u")[1].split("_")[0])
        snaps.append(((u + 1) * 6144 / 1e6, u, 2 * sum(map(lap, rows(p)))))
    snaps.sort()
    ax[2].plot([s[0] for s in snaps], [s[2] for s in snaps], "o-", color="#006d2c", lw=0.8, ms=2.5)
    pick = [s for s in snaps if s[1] == sub["ppo_update"]]
    if pick:
        ax[2].plot(pick[0][0], pick[0][2], "o", mfc="none", mec="#d94801", ms=7, label="submitted")
        ax[2].legend(frameon=False, fontsize=6, loc="lower right")
    ax[2].set(xlabel="decisions (million)", ylabel="finished laps (%)", title="(c) PPO: 50 selection tracks", ylim=(50, 100))
    f.tight_layout(pad=0.4, w_pad=1.2)
    f.savefig(GEN / "curves.pdf")
    f.savefig(GEN / "curves.png", dpi=200)


def test_figure(im: list[dict], pp: list[dict]) -> None:
    f, ax = plt.subplots(1, 2, figsize=(7.1, 1.9))
    pair = ((im, "#d94801", "Imitation_CNN"), (pp, "#006d2c", "PPO_Beta"))
    for r, c, n in pair:
        ax[0].hist([int(x["frames"]) for x in r if lap(x)], bins=np.arange(480, 1001, 20), color=c, alpha=0.6, label=n)
        ax[1].plot(range(1, len(r) + 1), sorted(float(x["reward"]) for x in r), ".-", color=c, lw=0.8, ms=3, label=n)
    ax[0].set(xlabel="frames per finished lap", ylabel="tracks", title="(a) Lap time")
    ax[1].set(xlabel="rank of the track", ylabel="reward", title="(b) Reward")
    ax[0].legend(frameon=False, fontsize=6)
    ax[1].legend(frameon=False, fontsize=6, loc="lower right")
    f.tight_layout(pad=0.4, w_pad=1.2)
    f.savefig(GEN / "test.pdf")


def main() -> None:
    GEN.mkdir(exist_ok=True)
    sub, t = json.loads((RES / "submission.json").read_text()), json.loads((RES / "timings.json").read_text())
    im = table("TestIm", RES / "test100_Imitation_CNN.csv")
    pp = table("TestPpo", RES / "test100_PPO_Beta.csv")
    paired("Test", im, pp)
    paired("Sel", table("SelIm", ROOT / sub["imitation_selection_csv"]), table("SelPpo", ROOT / sub["ppo_selection_csv"]))
    table("SelBcOne", RES / "agent_A_bc_v2_selection50.csv")

    table("SelNoRule", RES / "agent_A_bc_ens234_selection50.csv")
    table("ScrNoRule", RES / "screen/im_gas100.csv")
    table("ScrRule", RES / "screen/im_gas40.csv")
    teacher = json.loads((RES / "recovery_200seed_before_after.json").read_text())
    macros.update({"TeacherLaps": str(teacher["after"]["n_laps"]), "TeacherN": str(len(teacher["seeds"])),
                   "TeacherReward": f"{teacher['after']['reward_mean']:.1f}"})
    if im and pp:
        test_figure(im, pp)
        lost = [float(r["tile_frac"]) for r in pp if not lap(r)]
        macros.update({"PpoFail": str(len(lost)), "PpoFailNear": str(sum(x >= 0.98 for x in lost)), "PpoFailFar": str(sum(x < 0.98 for x in lost))})
    macros["SecGap"] = f"{float(macros['TestFrameGap']) / 50:.1f}" if im and pp else "TBD"
    macros["SnapMin"] = str(min(sum(map(lap, rows(p))) for p in RES.glob("agent_B_ppo_v3_u*_selection50.csv")))
    col, bc = t["collect"], t["bc_train"]
    dag = [col[f"dagger{r}"] for r in (1, 2, 3)]
    q = {int(r["update"]): r for r in rows(RES / "training_curves/ppo_v3.csv")}
    s = q[sub["ppo_update"]]
    macros.update({
        "Tune": hm(t["expert_tuning_s"]), "ColExpert": hm(col["expert"]["wall_s"]), "ColDagger": hm(sum(d["wall_s"] for d in dag)),
        "ColTotal": hm(col["expert"]["wall_s"] + sum(d["wall_s"] for d in dag)), "ExpertFrames": f"{col['expert']['frames']:,}",
        "DaggerFrames": f"{sum(d['frames'] for d in dag):,}", "AllFrames": f"{col['expert']['frames'] + sum(d['frames'] for d in dag):,}",
        "BcTrain": hm(sum(v["wall_s"] for v in bc.values())), "BcEpochs": str(sum(v["epochs"] for v in bc.values())),
        "PpoTrain": hm(float(s["wall_time_s"])), "PpoTrainAll": hm(t["ppo_train"]["end"]["wall_s"]),
        "PpoSteps": f"{int(s['global_step']) / 1e6:.1f}", "PpoFramesM": f"{2 * int(s['global_step']) / 1e6:.1f}",
        "PpoStepsAll": f"{t['ppo_train']['end']['decisions'] / 1e6:.1f}", "StageOne": f"{t['ppo_train']['stage1']['decisions'] / 1e6:.2f}",
        "NSnap": str(len(list(RES.glob("agent_B_ppo_v3_u*_selection50.csv")))),
    })
    (GEN / "numbers.tex").write_text("".join(f"{BS}newcommand{{{BS}{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    figure(sub)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", "generated", "report.tex"], cwd=HERE,
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise SystemExit(r.stdout[-3000:])
    print([ln for ln in r.stdout.splitlines() if "Overfull" in ln or "Output written" in ln])
    shutil.copy(GEN / "report.pdf", OUT)
    print({k: v for k, v in macros.items()})


if __name__ == "__main__":
    main()
