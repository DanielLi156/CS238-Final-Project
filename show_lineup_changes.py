"""Where does rollout's lineup differ from greedy's, and at which fatigue levels?

Reads fatigue_sweep_lineups.csv and fatigue_sweep.csv (from fatigue_sweep.py).
For each meet, groups consecutive fatigue levels where rollout picks the same lineup and
lists every event where that lineup differs from greedy (who comes in, who goes out).
Writes lineup_changes.md and fig_lineup_changes (.png/.pdf): a grid of events x fatigue
levels with the cells where rollout differs from greedy filled.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from first_model import FATIGUE_PER_RACE, MATCHES, MEN_INDIVIDUAL_EVENTS

MEETS = {"csl_match_3": "Match #3", "csl_match_5": "Match #5", "csl_wild_card": "Wild Card"}
lineups = pd.read_csv("fatigue_sweep_lineups.csv")
scores = pd.read_csv("fatigue_sweep.csv")


def short(name: str) -> str:
    """'Sander Kiær Sørensen' -> 'Kiær Sørensen'; 'Evangelos Efrai NTOUMAS' -> 'Ntoumas'."""
    special = {"Sander Kiær Sørensen": "Kiær Sørensen", "Evangelos Efrai NTOUMAS": "Ntoumas"}
    return special.get(name, name.split()[-1])


def swap(greedy: str, rollout: str) -> str:
    g, r = set(greedy.split(" & ")), set(rollout.split(" & "))
    out = ", ".join(short(s) for s in sorted(r - g))
    gone = ", ".join(short(s) for s in sorted(g - r))
    return f"{out} in for {gone}"


lines = ["# Where rollout's lineup differs from greedy's", "",
         "Per-race fatigue swept from 0% to 5% (half-life 10 min). Greedy's lineup is the same at every level.",
         "Within each meet, levels with the same rollout lineup are grouped.", ""]
for match in MATCHES:
    d = lineups[lineups["match"] == match]
    lines += [f"## {MEETS[match]}", ""]
    greedy = d[d["fatigue_per_race"] == 0].set_index("event")["greedy"]
    lines += ["Greedy: " + "; ".join(f"{e} {' & '.join(short(s) for s in greedy[e].split(' & '))}"
                                     for e in MEN_INDIVIDUAL_EVENTS), ""]
    lines += ["| Fatigue per race | Rollout − greedy (points) | Where rollout differs |", "|---|---|---|"]
    groups = []  # (levels, lineup signature)
    for level, g in d.groupby("fatigue_per_race", sort=True):
        sig = tuple(g.set_index("event").loc[MEN_INDIVIDUAL_EVENTS, "rollout"])
        if groups and groups[-1][1] == sig:
            groups[-1][0].append(level)
        else:
            groups.append(([level], sig))
    for levels, sig in groups:
        diffs = [f"{e}: {swap(greedy[e], r)}" for e, r in zip(MEN_INDIVIDUAL_EVENTS, sig) if set(r.split(' & ')) != set(greedy[e].split(' & '))]
        s = scores[(scores["match"] == match) & scores["fatigue_per_race"].isin(levels)]["rollout_minus_greedy"]
        rng = f"{levels[0]:.2%}" if len(levels) == 1 else f"{levels[0]:.2%} – {levels[-1]:.2%}"
        gain = f"{s.min():+.1f}" if len(levels) == 1 else f"{s.min():+.1f} to {s.max():+.1f}"
        lines.append(f"| {rng} | {gain} | {'; '.join(diffs) or 'same as greedy'} |")
    lines.append("")

with open("lineup_changes.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
print("Saved lineup_changes.md")

# Grid figure: events (rows) x fatigue levels (columns); filled = rollout differs from greedy
TEXT, TEXT_2, FILL, EMPTY = "#191919", "#666666", "#00b894", "#f2f2f2"
levels = sorted(lineups["fatigue_per_race"].unique())
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, match in zip(axes, MATCHES):
    d = lineups[lineups["match"] == match]
    for i, event in enumerate(MEN_INDIVIDUAL_EVENTS):
        for j, level in enumerate(levels):
            row = d[(d["event"] == event) & (d["fatigue_per_race"] == level)].iloc[0]
            differs = set(row["rollout"].split(" & ")) != set(row["greedy"].split(" & "))
            ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, color=FILL if differs else EMPTY, lw=0))
    fitted = levels.index(FATIGUE_PER_RACE)
    ax.axvline(fitted + 0.5, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xlim(0, len(levels))
    ax.set_ylim(len(MEN_INDIVIDUAL_EVENTS), 0)
    ax.set_xticks([levels.index(x) + 0.5 for x in levels if round(x * 100, 2) % 1 == 0])
    ax.set_xticklabels([f"{x:.0%}" for x in levels if round(x * 100, 2) % 1 == 0], color=TEXT_2)
    ax.set_yticks([i + 0.5 for i in range(len(MEN_INDIVIDUAL_EVENTS))])
    ax.set_yticklabels(MEN_INDIVIDUAL_EVENTS, color=TEXT)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(MEETS[match], loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel("Fatigue added per race")
axes[0].text(levels.index(FATIGUE_PER_RACE) + 0.6, -0.15, "fitted 3%", fontsize=8, color=TEXT_2)
handles = [plt.Rectangle((0, 0), 1, 1, color=FILL), plt.Rectangle((0, 0), 1, 1, color=EMPTY)]
fig.legend(handles, ["Rollout's pair differs from greedy's", "Same pair as greedy"], loc="upper center",
           ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.suptitle("Which events rollout changes, by fatigue level", x=0.01, y=1.1, ha="left", color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig("fig_lineup_changes.png", dpi=200, bbox_inches="tight")
fig.savefig("fig_lineup_changes.pdf", bbox_inches="tight")
print("Saved fig_lineup_changes.png / .pdf")
