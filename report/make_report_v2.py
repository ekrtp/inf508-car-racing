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


DEMO = "--demo" in sys.argv  # layout test with stand-in numbers from runs/demo; never keep its output


def curve(name: str) -> list[dict]:
    p = R2 / "curves" / f"{name}.csv"
    if DEMO and not p.exists():
        p = HERE.parent / f"runs/race/{name}/log.csv"
    return rows(p) if p.exists() else []


def cap(t: str) -> str:
    return t[0].upper() + t[1:]


def words(pp: list[dict]) -> None:
    """Sentences that depend on who won, so that the text cannot contradict the table."""
    a, b, p = "the imitation agent", "PPO", macros["NewMcN"]
    laps = {a: int(macros["NewImLaps"]), b: int(macros["NewPpoLaps"])}
    gap = int(macros["NewFrameGap"])  # imitation minus PPO on the tracks that both finished
    fast, more = (b if gap > 0 else a), max(laps, key=laps.get)
    chance = not p.startswith("<") and float(p) >= 0.05
    macros["NewP"] = "p" + (p if p.startswith("<") else "=" + p)
    even = abs(gap) < 5
    macros["GapText"] = (f"their lap times were about equal (mean difference {abs(gap)} frames)" if even else
                         f"{fast} was faster by {abs(gap)} frames ({abs(gap) / 50:.1f}\\,s) on average")
    lost = [float(r["tile_frac"]) for r in pp if not lap(r)]
    macros["FailText"] = (f"PPO lost {len(lost)} lap{'s' * (len(lost) > 1)}, {sum(x >= 0.98 for x in lost)} of them with at least 98\\,\\% of the tiles." if lost else
                          "PPO lost no lap.")
    if laps[a] == laps[b]:
        t = "Both agents finished the same number of laps on the new test tracks"
    else:
        t = f"{cap(more)} finished more laps on the new test tracks" + (", but the difference is within chance" if chance else "")
    t += "; their lap times are about equal." if even else f"; {fast} is the faster one."
    if laps[a] == laps[b] or more == fast or even:
        t += f" For a race we would choose {more if even and laps[a] != laps[b] else fast}." if not (even and laps[a] == laps[b]) else ""
    else:
        t += f" For a race that counts only finished laps we would choose {more}; for the best single lap, {fast}."
    macros["DriveText"] = t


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
    im, pp = (table(p, (HERE.parent / "runs/demo" if DEMO else R2) / f"test2_{n}.csv") for p, n in (("NewIm", "Imitation_CNN"), ("NewPpo", "PPO_Beta")))
    paired("New", im, pp)
    if im and pp:
        words(pp)
    else:
        macros.update(dict.fromkeys(("NewP", "GapText", "FailText", "DriveText"), "TBD"))
    table("OldIm", RES / "test100_Imitation_CNN.csv")
    table("OldPpo", RES / "test100_PPO_Beta.csv")
    table("SelIm", R2 / f"{sub['imitation']['run']}_selection2.csv")
    table("SelPpo", R2 / ("p3_selection2.csv" if DEMO else f"{sub['ppo']['run']}_selection2.csv"))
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
    up = int(ppo[-1]["update"]) if DEMO else up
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
    if "--final" in sys.argv and not DEMO:
        if tbd or "TBD" in (HERE / "report_v2.tex").read_text(encoding="utf-8"):
            raise SystemExit("not final: something is still TBD")
        shutil.copy(GEN / "report_v2.pdf", OUT)
        print("copied to", OUT)


if __name__ == "__main__":
    main()
