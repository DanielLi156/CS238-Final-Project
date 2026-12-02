"""Figures for the fatigue sweep (reads fatigue_sweep.csv from fatigue_sweep.py).

Writes PNG and PDF versions (PDF for the LaTeX report) of:
  fig_fatigue_points: Stanford's simulated points vs fatigue, one panel per meet
  fig_fatigue_loss:   points lost to fatigue relative to 0%, one panel per meet
  fig_fatigue_gain:   rollout's, MCTS's and fatigue-aware greedy's gain over greedy, one panel per meet
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from first_model import FATIGUE_HALF_LIFE_MIN, FATIGUE_PER_RACE

df = pd.read_csv("fatigue_sweep.csv")
df["pct"] = df["fatigue_per_race"] * 100
FITTED = FATIGUE_PER_RACE * 100

MEETS = {"csl_match_3": "Match #3", "csl_match_5": "Match #5", "csl_wild_card": "Wild Card"}
# Categorical slots 1-5 in order (blue, orange, aqua, yellow, magenta; validated on the
# adjacent pairlist); identity also carried by marker, line style, direct label and legend,
# because slots 2-5 are below 3:1 contrast on white.
LINEUPS = [  # column, label, color, marker
    ("actual", "Coaches", "#257de0", "o"),
    ("greedy", "Greedy", "#f47230", "s"),
    ("rollout", "Rollout", "#00b894", "^"),
    ("mcts", "MCTS", "#f2a600", "D"),   # slot 4; dashed so it stays visible where it overlaps rollout
    ("fatigue_greedy", "Fatigue-aware greedy", "#ee7fac", "v"),   # slot 5; dotted
]
LINESTYLE = {"mcts": "--", "fatigue_greedy": ":"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def style(ax, title):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.axvline(FITTED, color=TEXT_2, linestyle="--", linewidth=1, zorder=0)
    ax.set_xlabel("Fatigue added per 100-yard race (%)")
    ax.set_xticks(range(0, 6))


def label_end(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT)


def save(fig, name):
    fig.savefig(f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png / .pdf")


def lineup_panels(value, ylabel, name, suptitle, sharey):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=sharey)
    for ax, (match, meet) in zip(axes, MEETS.items()):
        d = df[df["match"] == match].sort_values("pct")
        for col, label, color, marker in LINEUPS:
            y = value(d, col)
            ax.plot(d["pct"], y, color=color, linewidth=1.5, marker=marker, markersize=5,
                    linestyle=LINESTYLE.get(col, "-"), markevery=4, markeredgecolor="white",
                    markeredgewidth=1, label=label)
        # 5 series: no end labels (they collide); identity comes from the legend, marker
        # shape and line style. The numbers are in fatigue_sweep.csv.
        style(ax, meet)
        ax.set_xlim(0, 5.2)
    axes[0].set_ylabel(ylabel)
    axes[0].text(FITTED, 1.0, " fitted 3%", transform=axes[0].get_xaxis_transform(),
                 fontsize=8, color=TEXT_2, va="top")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(suptitle, x=0.01, y=1.12, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    save(fig, name)


# 1. Points vs fatigue
lineup_panels(lambda d, c: d[c], "Stanford men's points (simulated)", "fig_fatigue_points",
              f"Stanford's expected men's points (individual + 4x50 relay + Skins + Super Skins) as fatigue increases (per 100; longer races tire more; half-life {FATIGUE_HALF_LIFE_MIN:.0f} min)",
              sharey=False)

# 2. Points lost to fatigue, relative to each lineup's score at 0%
lineup_panels(lambda d, c: d[c] - d[c].iloc[0], "Change from 0% fatigue (points)", "fig_fatigue_loss",
              "Points lost to fatigue (relays and Skins scored, actual entrants): the coaches lose least; the planners recover part of greedy's loss",
              sharey=True)

# 3. Gain over greedy: rollout and MCTS, one panel per meet
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, (match, meet) in zip(axes, MEETS.items()):
    d = df[df["match"] == match].sort_values("pct")
    for col, label, color, marker, ls in [("rollout_minus_greedy", "Rollout", "#00b894", "^", "-"),
                                          ("mcts_minus_greedy", "MCTS", "#f2a600", "D", "--"),
                                          ("fatigue_greedy_minus_greedy", "Fatigue-aware greedy", "#ee7fac", "v", ":")]:
        ax.plot(d["pct"], d[col], color=color, linewidth=1.5, linestyle=ls, marker=marker, markersize=5,
                markevery=4, markeredgecolor="white", markeredgewidth=1, label=label)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    style(ax, meet)
    ax.set_xlim(0, 5.9)
    ends = sorted(((d[c].iloc[-1], l) for c, l in [("rollout_minus_greedy", "Rollout"), ("mcts_minus_greedy", "MCTS"),
                                                   ("fatigue_greedy_minus_greedy", "Fatigue-aware greedy")]), reverse=True)
    placed = []
    for y_end, label in ends:
        y_txt = min([y_end] + [p - 1.1 for p in placed])
        placed.append(y_txt)
        ax.annotate(label, (d["pct"].iloc[-1], y_txt), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
axes[0].set_ylabel("Points above greedy")
axes[0].text(FITTED, 1.0, " fitted 3%", transform=axes[0].get_xaxis_transform(), fontsize=8, color=TEXT_2, va="top")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
fig.suptitle("Gain over greedy grows with fatigue; fatigue-aware greedy loses points at Match #5 by tiring a Skins swimmer",
             x=0.01, y=1.12, ha="left", color=TEXT, fontsize=12)
fig.tight_layout()
save(fig, "fig_fatigue_gain")
