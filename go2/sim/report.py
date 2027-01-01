"""The tables of docs/go2.md, docs/go2-docking.md and docs/go2-cmu.md, and the figure, from the measured walks and dockings.

python -m sim.report                # print the tables of go2/results/, draw docs/figures/go2_sensors.png
python -m sim.report collect DIR    # first convert DIR/*.jsonl to go2/results/*.csv: the output of sim.batch and sim.dock, and as
                                    # cmu_*.jsonl that of sim.ros_robot with programs of CMU's autonomy_stack_go2
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from .batch import wilson

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "go2" / "results"
BLIND, CAREFUL = ("main", "more"), ("careful",)  # tests: people who do not look at the robot, people who wait for it
SCENES = [(BLIND, "pillars", "Pillars"), (BLIND, "low", "Low boxes\n(12 to 28 cm)"), (CAREFUL, "people", "People\nwho wait"),
          (CAREFUL, "mixed", "Everything,\npeople wait"), (BLIND, "people", "People who\ndo not look"), (BLIND, "mixed", "Everything, people\ndo not look")]
SENSORS = {"lidar": "Mid-360 only", "camera": "D435i only", "both": "Both"}
PEOPLE = {"dock3": "wait", "dock5": "do not look", "dock6": "do not look",  # --person careful: wait, blind: do not look
          "mission1": "wait", "mission2": "wait", **{f"mission{i}": "do not look" for i in range(3, 9)},
          "mission9": "nobody", "mission10": "wait", "mission11": "do not look", "mission12": "nobody"}
# In the other tests of the dock, nobody is there. mission2, 4, 6 and 8: with --battery 28
FULL, STILL, NO_EXIT, OWN = "both rules", "robot may not step aside", "robot does not keep a way out", "lidar in the head"
HOW = {"dock6": STILL, "mission5": STILL, "mission6": STILL,  # with --set step_aside=false
       "mission7": NO_EXIT, "mission8": NO_EXIT,  # with --set shield.exit_time=0
       "mission9": OWN, "mission10": OWN, "mission11": OWN}  # with --own-lidar
STEPS = ["goto", "wait", "dock", "undock"]


def collect(folder):
    """One row per walk, docking and mission, without the details that only matter for debugging."""
    walks, docks, missions, cmu = [], [], [], []
    for f in sorted(Path(folder).glob("*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            if f.stem.startswith("cmu_"):
                cmu.append([f.stem[4:], "CMU" if r["interface"] == "utlidar" else "FAST-LIO", "yes" if r["route_planner"] else "no",
                            {None: "nobody", "careful": "wait", "blind": "do not look"}[r["person"]], "yes" if r["furniture"] else "no", r["seed"], r["outcome"],
                            r["hit"] or "", r["time"], len(r["docked"]), " ".join(map(str, r["attempts"])),
                            round(100 * max((abs(d[1]) for d in r["docked"]), default=0), 1) if r["docked"] else "", " ".join(f"{100 * v:.0f}" for v in r["closest_to_waypoints_m"]),
                            r["odometry"]["mean_error_cm"], r["odometry"]["largest_cm"]])
            elif f.stem.startswith("dock"):
                e = r.get("error") or ["", "", ""]
                docks.append([f.stem, PEOPLE.get(f.stem, "nobody"), r["seed"], r["outcome"], r["hit"] or "", r.get("attempts", ""), round(r["time"], 1),
                              *(round(100 * v, 2) if v != "" else "" for v in e[:2]), round(e[2], 2) if e[2] != "" else "", "; ".join(r.get("reasons", []))])
            elif f.stem.startswith("mission"):
                steps = Counter(p[3] for p in r["path"])
                missions.append([f.stem, PEOPLE[f.stem], r["seed"], r["outcome"], r["hit"] or "", round(r["time"], 1), " ".join(str(d[3]) for d in r["docked"]),
                                 " ".join(f"{100 * g:.0f}" for g in r["goals"]), r["path"][-1][3] if r["outcome"] != "done" else "",
                                 *(round(r["time"] * steps[k] / len(r["path"]), 1) for k in STEPS)])
            else:
                walks.append([f.stem, r["config"], r["kind"], r["seed"], r["outcome"], r["hit"] or "", round(r["time"], 1), round(r["path"], 1)])
    RESULTS.mkdir(exist_ok=True)
    for name, head, rows in (("walks", "test config scene seed outcome hit time_s path_m", walks),
                             ("dockings", "test people seed outcome hit attempts time_s x_cm y_cm turn_deg reasons", docks),
                             ("missions", "test people seed outcome hit time_s attempts_of_each_docking waypoint_errors_cm ended_in "
                              + " ".join(f"{k}_s" for k in STEPS), missions),
                             ("cmu", "test slam route_planner people furniture seed outcome hit time_s charged attempts_of_each_docking largest_y_cm "
                              "closest_to_waypoints_cm position_error_cm largest_position_error_cm", cmu)):
        if not rows:
            continue
        with open(RESULTS / f"{name}.csv", "w", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(head.split())
            w.writerows(rows)
        print(f"{name}.csv: {len(rows)} rows")


def read(name):
    with open(RESULTS / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def cell(rows):
    n, k = len(rows), sum(r["outcome"] == "success" for r in rows)
    lo, hi = wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi, n


def why(rows):
    """The outcomes other than success, the most frequent first."""
    names = {"person walked into it": "person walked into the robot", "person": "robot walked into a person", "low": "hit a low box",
             "pillar": "hit a pillar", "pole": "hit a pole", "fall": "fell", "timeout": "did not arrive in time", "wrong place": "stopped at a wrong place"}
    count = {}
    for r in rows:
        if r["outcome"] != "success":
            key = r["hit"] if r["outcome"] == "collision" else r["outcome"]
            count[key] = count.get(key, 0) + 1
    return ", ".join(f"{names.get(k, k)} {v}" for k, v in sorted(count.items(), key=lambda x: -x[1])) or "-"


def walk_tables():
    rows = read("walks")
    print("\nSuccess with each sensor (95% range)\n\n| Scene | " + " | ".join(SENSORS.values()) + " |\n|---|---|---|---|")
    main = {}
    for i, (tests, k, title) in enumerate(SCENES):
        for s in SENSORS:
            main[i, s] = cell([x for x in rows if x["test"] in tests and x["config"] == s and x["scene"] == k])
        print("| " + title.replace("\n", " ") + " | " + " | ".join("{:.0f}% ({:.0f} to {:.0f})".format(*main[i, s]) for s in SENSORS) + " |")
    print("walks per cell:", [[main[i, s][3] for s in SENSORS] for i in range(len(SCENES))])
    print("\nReasons, all tests\n\n| Test | Scene | Walks | Success | 95% range | Not a success because |\n|---|---|---|---|---|---|")
    seen = []
    for x in rows:
        key = (x["config"] if x["test"] in ("main", "more") else x["test"] + ": " + x["config"], x["scene"])
        if key not in seen:
            seen.append(key)
    for c, k in seen:
        r = [x for x in rows if (x["config"] if x["test"] in ("main", "more") else x["test"] + ": " + x["config"]) == c and x["scene"] == k]
        p, lo, hi, n = cell(r)
        print(f"| {c} | {k} | {n} | {p:.0f}% | {lo:.0f} to {hi:.0f} | {why(r)} |")
    return main


def who(test, rows):
    return rows[0]["people"] + (f", {HOW[test]}" if test in HOW else "")


def dock_tables():
    rows = read("dockings")
    print("\nDockings\n\n| Test | People | Docked | At the first attempt | Median time | Position in 95% of the dockings | Not docked because |\n|---|---|---|---|---|---|---|")
    for t in dict.fromkeys(r["test"] for r in rows):
        r = [x for x in rows if x["test"] == t]
        ok = [x for x in r if x["outcome"] == "docked"]
        q = [sorted(abs(float(x[c])) for x in ok)[max(0, round(0.95 * len(ok)) - 1)] for c in ("x_cm", "y_cm", "turn_deg")]
        bad = {}
        for x in r:
            if x["outcome"] != "docked":
                key = f"{x['outcome']} {x['hit']}".strip()
                bad[key] = bad.get(key, 0) + 1
        print(f"| {t} | {who(t, r)} | {len(ok)} of {len(r)} | {sum(x['attempts'] == '1' for x in ok)} | {statistics.median(float(x['time_s']) for x in ok):.0f} s | "
              f"{q[0]:.1f} cm, {q[1]:.1f} cm, {q[2]:.1f} degrees | {', '.join(f'{k} {v}' for k, v in bad.items()) or '-'} |")
    rows = read("missions")
    print("\nMissions\n\n| Test | People | Completed | Dockings | At the first attempt | From the waypoints (median, largest) | Not completed because |\n|---|---|---|---|---|---|---|")
    for t in dict.fromkeys(r["test"] for r in rows):
        r = [x for x in rows if x["test"] == t]
        a = [int(v) for x in r for v in x["attempts_of_each_docking"].split()]
        g = [float(v) for x in r for v in x["waypoint_errors_cm"].split()]
        bad = ", ".join(f"{k} {v}" for k, v in Counter(f"{x['outcome']} {x['hit']}".strip() for x in r if x["outcome"] != "done").most_common())
        print(f"| {t} | {who(t, r)} | {sum(x['outcome'] == 'done' for x in r)} of {len(r)} | {len(a)} | {a.count(1)} | {statistics.median(g):.0f} cm, {max(g):.0f} cm | {bad or '-'} |")
    print("\nCollisions with people per minute of each step, people who do not look\n\n| | " + " | ".join(STEPS) + " |\n|---|" + "---|" * len(STEPS))
    for how in (STILL, NO_EXIT, FULL):
        r = [x for x in rows if x["people"] == "do not look" and HOW.get(x["test"], FULL) == how]
        n, m = Counter(x["ended_in"] for x in r if "person" in x["hit"]), {k: sum(float(x[f"{k}_s"]) for x in r) / 60 for k in STEPS}
        print(f"| {how} | " + " | ".join(f"{n[k] / m[k]:.2f} ({n[k]} in {m[k]:.0f} min)" if m[k] else "-" for k in STEPS) + " |")
    print("\nTime of the completed missions (median), and of their ways to the waypoints\n\n| Test | People | Mission | Ways |\n|---|---|---|---|")
    for t in dict.fromkeys(r["test"] for r in rows):
        r = [x for x in rows if x["test"] == t and x["outcome"] == "done"]
        print(f"| {t} | {who(t, r)} | {statistics.median(float(x['time_s']) for x in r):.0f} s | {statistics.median(float(x['goto_s']) for x in r):.0f} s |")


def cmu_tables():
    rows = read("cmu")
    print("\nWith programs of CMU\n\n| Test | SLAM | Route planner | People | Walls | Completed | Waypoints reached (within 1 m) | Dockings | At the first attempt "
          "| Time (median) | Error of the position (mean of the median run, largest) | Not completed because |\n|" + "---|" * 12)
    group = lambda x: (x["test"], x["slam"], x["route_planner"], x["people"],  # noqa: E731
                       "-" if not x["test"].startswith("building") else "furniture" if x["furniture"] == "yes" else "bare")
    for key in dict.fromkeys(map(group, rows)):
        r = [x for x in rows if group(x) == key]
        ok = [x for x in r if x["outcome"] == ("timeout" if key[0] == "docks" else "done")]  # the repeated dockings only end with the time
        a = [int(v) for x in r for v in x["attempts_of_each_docking"].split()]
        bad = ", ".join(f"{k} {v}" for k, v in Counter(f"{x['outcome']} {x['hit']}".strip() for x in r if x not in ok).most_common())
        e, d = [float(x["position_error_cm"]) for x in r], [float(v) for x in r for v in x["closest_to_waypoints_cm"].split()]
        print("| " + " | ".join(key) + f" | {len(ok)} of {len(r)} | {sum(v < 100 for v in d)} of {len(d)} | {len(a)} | {a.count(1)} | {statistics.median([float(x['time_s']) for x in ok] or [0]):.0f} s | "
              f"{statistics.median(e):.0f} cm, {max(float(x['largest_position_error_cm']) for x in r):.0f} cm | {bad or '-'} |")


def figure(main, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, bg = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"  # as in navrl_lab/tools/figures.py
    color = {"lidar": "#2a78d6", "camera": "#eb6834", "both": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=130)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.grid(True, axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    width = 0.24
    for j, (s, label) in enumerate(SENSORS.items()):
        for i in range(len(SCENES)):
            p, lo, hi, _ = main[i, s]
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, p, width, color=color[s], label=label if i == 0 else None)
            ax.plot([x, x], [lo, hi], color=ink, lw=1.2, solid_capstyle="butt")
            ax.text(x, 3, f"{p:.0f}", ha="center", va="bottom", fontsize=9, color="white" if s == "lidar" else ink)
    ax.set_xticks(range(len(SCENES)), [s[2] for s in SCENES])
    ax.tick_params(axis="x", colors=ink, labelsize=9)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("walks without a collision or fall [%]", color=ink2, fontsize=9)
    fig.legend(loc="upper left", bbox_to_anchor=(0.075, 0.99), ncols=3, frameon=False, fontsize=9.5, labelcolor=ink)
    fig.text(0.98, 0.955, "lines: 95% range", ha="right", fontsize=8.5, color=ink2)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.12)
    fig.savefig(path, facecolor=bg)
    print("wrote", path)


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2])
    m = walk_tables()
    dock_tables()
    cmu_tables()
    figure(m, ROOT / "docs" / "figures" / "go2_sensors.png")
