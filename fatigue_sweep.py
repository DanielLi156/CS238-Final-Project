"""How much does fatigue matter? Sweep the per-race fatigue from 0% to 5% (the fitted value is 3%).

At each level, fatigue-aware greedy, rollout and MCTS (1,000 iterations) re-optimise their
lineups under that fatigue; greedy and the coaches' actual lineup don't depend on fatigue,
so they stay fixed. All five are scored at that fatigue level on the same 5,000 fresh
simulated meets (common random numbers). The fatigue half-life stays at
first_model.FATIGUE_HALF_LIFE_MIN.

The (meet, level) runs are independent, so they run in parallel on all CPU cores. Each
run is deterministic (fixed seeds), so the results don't depend on the number of workers.

Writes fatigue_sweep.csv (scores) and fatigue_sweep_lineups.csv (every lineup) and
prints one table per meet.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from first_model import (
    FATIGUE_HALF_LIFE_MIN, MATCHES, MEN_INDIVIDUAL_EVENTS, actual_lineup, base_times, fatigue_greedy_lineup,
    fixed_swims, greedy_lineup,
)
from mcts import mcts_lineup
from rollout import EventScorer, evaluate, rollout_lineup

LEVELS = [round(0.0025 * i, 4) for i in range(21)]  # 0% to 5% in 0.25% steps
MCTS_ITERATIONS = 1000


def run(match: str, level: float) -> tuple[dict, list[dict]]:
    """One meet at one fatigue level: (score row, lineup rows)."""
    times = base_times(match)
    greedy, actual = greedy_lineup(times), actual_lineup(match)
    scorer = EventScorer(match, times, n_sims=5000, seed=12345)  # the same fresh draws at every level
    rollout = rollout_lineup(match, times, per_race=level)
    mcts = mcts_lineup(match, times, iterations=MCTS_ITERATIONS, per_race=level)
    fgreedy = fatigue_greedy_lineup(times, per_race=level, fixed=fixed_swims(match))
    pts = evaluate({"actual": actual, "greedy": greedy, "fatigue_greedy": fgreedy, "rollout": rollout, "mcts": mcts},
                   match, times, per_race=level, scorer=scorer)
    row = {"match": match, "fatigue_per_race": level, **{k: float(v.mean()) for k, v in pts.items()},
           "rollout_minus_greedy": float((pts["rollout"] - pts["greedy"]).mean()),
           "mcts_minus_greedy": float((pts["mcts"] - pts["greedy"]).mean()),
           "fatigue_greedy_minus_greedy": float((pts["fatigue_greedy"] - pts["greedy"]).mean()),
           "rollout_minus_actual": float((pts["rollout"] - pts["actual"]).mean()),
           "events_changed_vs_greedy": sum(set(r) != set(g) for r, g in zip(rollout, greedy)),
           "mcts_events_changed_vs_greedy": sum(set(m) != set(g) for m, g in zip(mcts, greedy))}
    lineup_rows = [{"match": match, "fatigue_per_race": level, "event": event,
                    "rollout": " & ".join(sorted(r)), "mcts": " & ".join(sorted(m)),
                    "fatigue_greedy": " & ".join(sorted(f)),
                    "greedy": " & ".join(sorted(g)), "actual": " & ".join(sorted(a))}
                   for event, r, m, f, g, a in zip(MEN_INDIVIDUAL_EVENTS, rollout, mcts, fgreedy, greedy, actual)]
    return row, lineup_rows


if __name__ == "__main__":
    jobs = [(m, lv) for m in MATCHES for lv in LEVELS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        results = list(pool.map(run, *zip(*jobs)))
    rows = [r for r, _ in results]
    lineup_rows = [x for _, lr in results for x in lr]

    for match in MATCHES:
        print(f"\n=== {match} (half-life {FATIGUE_HALF_LIFE_MIN:.0f} min) ===")
        print(f"{'fatigue/race':>12} {'actual':>8} {'greedy':>8} {'rollout':>8} {'mcts':>8} {'fat.greedy':>11} "
              f"{'rollout-greedy':>15} {'mcts-greedy':>12} {'fat.greedy-greedy':>18}")
        for row in (r for r in rows if r["match"] == match):
            print(f"{row['fatigue_per_race']:>11.2%} {row['actual']:8.1f} {row['greedy']:8.1f} {row['rollout']:8.1f} "
                  f"{row['mcts']:8.1f} {row['fatigue_greedy']:11.1f} {row['rollout_minus_greedy']:+15.1f} "
                  f"{row['mcts_minus_greedy']:+12.1f} {row['fatigue_greedy_minus_greedy']:+18.1f}")

    pd.DataFrame(rows).to_csv("fatigue_sweep.csv", index=False)
    pd.DataFrame(lineup_rows).to_csv("fatigue_sweep_lineups.csv", index=False)
    print("\nSaved fatigue_sweep.csv and fatigue_sweep_lineups.csv")
