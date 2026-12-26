"""Round 2 report. Every number in report_v2.tex is a macro computed here from tracked files; missing measurements print as TBD.

    uv run --no-project --python 3.12 --with matplotlib --with numpy python report/make_report_v2.py            # draft in report/generated/
    ... python report/make_report_v2.py --final      # also copies it to the submission folder; refuses while anything is TBD
"""
import json
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt

import numpy as np

from make_report import GEN, HERE, OUT, RES, hm, lap, macros, paired, rows, table, test_figure

R2 = RES / "round2"
BLUE, RED, GREEN, LIGHT = "#08519c", "#d94801", "#006d2c", "#74c476"


def curve(name: str) -> list[dict]:
    p = R2 / "curves" / f"{name}.csv"
    return rows(p) if p.exists() else []


def gap(prefix: str, im: list[dict], pp: list[dict]) -> None:
    """How many frames the imitation agent is faster on the tracks that both finished: mean and normal 95 % interval."""
    y = {r["seed"]: r for r in pp}
    d = np.array([int(y[r["seed"]]["frames"]) - int(r["frames"]) for r in im if lap(r) and lap(y[r["seed"]])])
    h = 1.96 * d.std(ddof=1) / len(d) ** 0.5
    macros.update({prefix + "Gap": f"{d.mean():.1f}", prefix + "GapLo": f"{d.mean() - h + 0:.1f}".replace("-0.0", "0.0"), prefix + "GapHi": f"{d.mean() + h:.1f}"})


def checks(im: list[dict], pp: list[dict]) -> None:
    """The results text is written by hand; stop if the numbers no longer fit it."""
    li, lp = sum(map(lap, im)), sum(map(lap, pp))
    assert (li, lp) == (99, 98) and float(macros["NewMcN"]) > 0.05 and 4 < float(macros["NewGap"]) < 6 and 4 < float(macros["SelGap"]) < 6
    macros["LostTiles"] = f"{100 * min(float(r['tile_frac']) for r in im + pp if not lap(r)):.1f}"
    macros["GapSec"] = f"{float(macros['NewGap']) / 50:.1f}"


def figure(ppo: list[dict]) -> None:
    f, ax = plt.subplots(1, 3, figsize=(7.1, 1.7))
    off = 0.0
    for name, col, lab in (("t1", "#9ecae1", "stage 1"), ("s0.04", "#4292c6", "stage 2"), ("t3", BLUE, "stage 3")):
        r = curve(name)
        e = [q for q in r if q["eval_frames"] not in ("", "nan")]
        ax[0].plot([off + int(q["decisions"]) / 1e6 for q in e], [float(q["eval_frames"]) for q in e], ".-", color=col, lw=1, ms=3, label=lab)
        off += int(r[-1]["decisions"]) / 1e6
    ax[0].set(xlabel="decisions (million)", ylabel="frames per finished lap", title="(a) Teacher (simulator state)")
    r = [q for q in curve("d1") if q["clean_laps"]]
    ax[1].plot([int(q["frames"]) / 2e6 for q in r], [float(q["loss"]) for q in r], color=RED, lw=1)
    ax[1].set(xlabel="labeled images (million)", ylabel="imitation loss", title="(b) Imitation_CNN: distillation", ylim=(0, None))
    if ppo:
        x = [int(q["decisions"]) / 1e6 for q in ppo]
        ax[2].plot(x, [100 * float(q["laps"]) for q in ppo], color=GREEN, lw=0.8)
        ax[2].axvline(next(int(q["decisions"]) for q in ppo if q["phase"] == "2") / 1e6, color="0.5", lw=0.7, ls="--")
        b = ax[2].twinx()
        r = [q for q in ppo if float(q["laps"]) > 0.2]
        b.plot([int(q["decisions"]) / 1e6 for q in r], [float(q["frames"]) for q in r], color=LIGHT, lw=0.8)
        b.set_ylabel("frames per lap (light)")
        b.spines["right"].set_visible(True)
    ax[2].set(xlabel="decisions (million)", ylabel="finished laps in % (dark)", title="(c) PPO_Beta: training episodes", ylim=(0, 102))
    ax[0].legend(frameon=False, fontsize=6, loc="upper right")
    f.tight_layout(pad=0.4, w_pad=1.2)
    f.savefig(GEN / "curves_v2.pdf")


def main() -> None:
    sub, t = json.loads((R2 / "submission.json").read_text()), json.loads((R2 / "timings.json").read_text())
    im, pp = (table(p, R2 / f"test2_{n}.csv") for p, n in (("NewIm", "Imitation_CNN"), ("NewPpo", "PPO_Beta")))
    paired("New", im, pp)
    table("OldIm", RES / "test100_Imitation_CNN.csv")
    table("OldPpo", RES / "test100_PPO_Beta.csv")
    si = table("SelIm", R2 / f"{sub['imitation']['run']}_selection2.csv")
    sp = table("SelPpo", R2 / f"{sub['ppo']['run']}_selection2.csv")
    gap("Sel", si, sp)
    gap("New", im, pp)
    checks(im, pp)
    test_figure(im, pp)
    table("SelOldIm", R2 / "v1_Imitation_CNN_selection2.csv")
    v1p = table("SelOldPpo", R2 / "v1_PPO_Beta_selection2.csv")
    lost = [float(r["tile_frac"]) for r in v1p if not lap(r)]
    macros.update({"OldLost": str(len(lost)), "OldLostNear": str(sum(x >= 0.98 for x in lost))})

    used = [t[k] for k in ("t1", "s0.04", "t3")]
    d = curve("d1")[-1]
    macros.update({"TeacherTime": hm(sum(x["wall_s"] for x in used)), "TeacherSteps": f"{sum(x['decisions'] for x in used) / 1e6:.0f}",
                   "DistTime": hm(t["d1"]["wall_s"]), "DistPick": hm(sub["imitation"]["wall_s"]), "DistImages": f"{int(d['frames']) / 2e6:.1f}"})
    macros["ImTotal"] = hm(sum(x["wall_s"] for x in used) + t["d1"]["wall_s"])
    last = [q for q in curve("t3") if q["eval_n"]][-1]
    macros.update({"TeacherLaps": last["eval_laps"], "TeacherN": last["eval_n"], "TeacherFrames": f"{float(last['eval_frames']):.0f}"})
    table("SelThree", R2 / "p3_selection2.csv")
    ppo, up = curve(sub["ppo"]["run"]), sub["ppo"].get("update")
    if ppo and up:
        q = {int(r["update"]): r for r in ppo}[up]
        macros.update({"PpoAllSteps": f"{int(ppo[-1]['decisions']) / 1e6:.1f}", "PpoAllTime": hm(int(ppo[-1]["wall_s"])), "PpoPick": hm(int(q["wall_s"]))})
        two = next(r for r in ppo if r["phase"] == "2")
        macros.update({"PpoSwitchSteps": f"{int(two['decisions']) / 1e6:.1f}", "PpoSwitchTime": hm(int(two["wall_s"])),
                       "PpoSwitchFrames": f"{float(two['frames']):.0f}", "PpoEndFrames": f"{float(ppo[-1]['frames']):.0f}"})
    else:
        macros.update(dict.fromkeys(("PpoAllSteps", "PpoAllTime", "PpoPick", "PpoSwitchSteps", "PpoSwitchTime", "PpoSwitchFrames", "PpoEndFrames"), "TBD"))
    figure(ppo)
    (GEN / "numbers_v2.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", "generated", "report_v2.tex"], cwd=HERE,
                           capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise SystemExit(r.stdout[-2500:])
    print([ln for ln in r.stdout.splitlines() if "Overfull" in ln or "Output written" in ln])
    tbd = [k for k, v in macros.items() if v == "TBD"]
    print("TBD:", len(tbd), "| nan used:", [k for k, v in macros.items() if v == "nan" and f"\\{k}" in (HERE / "report_v2.tex").read_text(encoding="utf-8")])
    if "--final" in sys.argv:
        if tbd or "TBD" in (HERE / "report_v2.tex").read_text(encoding="utf-8"):
            raise SystemExit("not final: something is still TBD")
        shutil.copy(GEN / "report_v2.pdf", OUT)
        print("copied to", OUT)


if __name__ == "__main__":
    main()
