"""Round 2 report. Every number in report_v2.tex is a macro computed here from tracked files; missing measurements print as TBD.

    uv run --no-project --python 3.12 --with matplotlib --with numpy python report/make_report_v2.py            # draft in report/generated/
    ... python report/make_report_v2.py --final      # also copies it to the submission folder; refuses while anything is TBD
"""
import json
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt

from make_report import GEN, HERE, OUT, RES, hm, lap, macros, paired, rows, table

R2 = RES / "round2"
BLUE, RED, GREEN, LIGHT = "#08519c", "#d94801", "#006d2c", "#74c476"


def curve(name: str) -> list[dict]:
    p = R2 / "curves" / f"{name}.csv"
    return rows(p) if p.exists() else []


def figure(stage3: list[dict]) -> None:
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
    for name, col, lab in (("ppo_v2", "#c7e9c0", "stage 1"), ("ppo_v3", LIGHT, "stage 2")):
        r = rows(RES / f"training_curves/{name}.csv")
        ax[2].plot([int(q["global_step"]) / 1e6 for q in r], [float(q["mean_train_ep_reward"]) / 10 for q in r], color=col, lw=0.7, label=lab + ": reward / 10")
    if stage3:
        x0 = macros["PpoTwoSteps"]
        r = [q for q in stage3 if int(q["episodes"]) >= 100]
        ax[2].plot([float(x0) + int(q["decisions"]) / 1e6 for q in r], [100 * float(q["laps"]) for q in r], color=GREEN, lw=0.8, label="stage 3: laps (%)")
    ax[2].set(xlabel="decisions (million)", title="(c) PPO_Beta: training episodes", ylim=(0, 105))
    for a, loc in ((ax[0], "upper right"), (ax[2], "lower right")):
        a.legend(frameon=False, fontsize=6, loc=loc)
    f.tight_layout(pad=0.4, w_pad=1.2)
    f.savefig(GEN / "curves_v2.pdf")


def main() -> None:
    sub, t = json.loads((R2 / "submission.json").read_text()), json.loads((R2 / "timings.json").read_text())
    im, pp = (table(p, R2 / f"test2_{n}.csv") for p, n in (("NewIm", "Imitation_CNN"), ("NewPpo", "PPO_Beta")))
    paired("New", im, pp)
    table("OldIm", RES / "test100_Imitation_CNN.csv")
    table("OldPpo", RES / "test100_PPO_Beta.csv")
    table("SelIm", R2 / f"{sub['imitation']['run']}_selection2.csv")
    table("SelPpo", R2 / f"{sub['ppo']['run']}_selection2.csv")
    table("SelOldIm", R2 / "v1_Imitation_CNN_selection2.csv")
    v1p = table("SelOldPpo", R2 / "v1_PPO_Beta_selection2.csv")
    lost = [float(r["tile_frac"]) for r in v1p if not lap(r)]
    macros.update({"OldLost": str(len(lost)), "OldLostNear": str(sum(x >= 0.98 for x in lost))})

    used = [t[k] for k in ("t1", "s0.04", "t3")]
    d = curve("d1")[-1]
    macros.update({"TeacherTime": hm(sum(x["wall_s"] for x in used)), "TeacherSteps": f"{sum(x['decisions'] for x in used) / 1e6:.0f}",
                   "DistTime": hm(t["d1"]["wall_s"]), "DistPick": hm(sub["imitation"]["wall_s"]), "DistImages": f"{int(d['frames']) / 2e6:.1f}"})
    last = [q for q in curve("t3") if q["eval_n"]][-1]
    macros.update({"TeacherLaps": last["eval_laps"], "TeacherN": last["eval_n"], "TeacherFrames": f"{float(last['eval_frames']):.0f}"})
    q = {int(r["update"]): r for r in rows(RES / "training_curves/ppo_v3.csv")}[1039]
    one = rows(RES / "training_curves/ppo_v2.csv")[-1]
    macros.update({"PpoOneSteps": f"{int(one['global_step']) / 1e6:.2f}", "PpoTwoSteps": f"{int(q['global_step']) / 1e6:.1f}",
                   "PpoTwoTime": hm(float(q["wall_time_s"]))})
    stage3, up = curve("p3"), sub["ppo"].get("update")
    if stage3 and up:
        s = {int(r["update"]): r for r in stage3}[up]
        macros.update({"PpoThreeSteps": f"{int(s['decisions']) / 1e6:.1f}", "PpoThreeTime": hm(int(s["wall_s"])),
                       "PpoAllSteps": f"{(int(q['global_step']) + int(s['decisions'])) / 1e6:.1f}",
                       "PpoAllTime": hm(float(q["wall_time_s"]) + int(s["wall_s"]))})
    else:
        macros.update(dict.fromkeys(("PpoThreeSteps", "PpoThreeTime", "PpoAllSteps", "PpoAllTime"), "TBD"))
    figure(stage3)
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
