"""Relays and Skins with Stanford's actual entrants: fatigue (Stage 1) and points.

1. Prints, per meet, which Stanford swimmers have fixed relay / Skins / Super Skins swims and when.
2. Evaluates actual / greedy / fatigue-aware greedy / rollout / MCTS (1,000 iterations) on
   the same 5,000 fresh draws under four settings (each policy re-plans under each):
     individual only : individual events scored, no relay/Skins fatigue (the earlier model)
     50 = 0.71 / 1.0 / 0.38 : also score the 4x50 Free Relay, Skins and Super Skins
       (relays_skins.py), with each relay leg / Skins round adding that fraction of a
       100's fatigue (0.71 = the distance rule, (50/100) ** 0.5, the default; 0.38 = fitted
       from round-to-round slowdowns in all CSL Skins and Super Skins).
   Individual races add fatigue by distance: (distance / 100) ** FATIGUE_DISTANCE_EXP.
   Totals are Stanford's men's points; with relays/Skins they compare to the real men's totals.
3. For each lineup (default setting), the fatigue the fixed swims add to its individual races,
   and what the planners changed vs the individual-only model.
Runs the (meet, setting) cases in parallel.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import first_model as fm
import rollout as ro

# (score relays/Skins?, fatigue of one fixed 50; None = distance rule, 0.71 of a 100)
SETTINGS = {"individual only": (False, 0.0), "50 = 0.71 (dist.)": (True, None), "50 = 1.0": (True, 1.0),
            "50 = 0.38": (True, 0.38)}
MAIN = "50 = 0.71 (dist.)"
NAMES = ["actual", "greedy", "fatigue_greedy", "rollout", "mcts"]
LABEL = {"actual": "Coaches", "greedy": "Greedy", "fatigue_greedy": "Fat.-aware greedy",
         "rollout": "Rollout", "mcts": "MCTS 1,000"}
REAL_MEN_TOTAL = {"csl_match_3": 254.0, "csl_match_5": 170.0, "csl_wild_card": 223.5}
REAL_EXTRA = {"csl_match_3": (10, 33, 82), "csl_match_5": (12, 20, 56), "csl_wild_card": (10, 26, 88)}


def run(match: str, setting: str):
    score, frac = SETTINGS[setting]
    ro.SCORE_RELAYS_SKINS, fm.FIFTY_FATIGUE_FRACTION = score, frac
    from mcts import mcts_lineup
    times = fm.base_times(match)
    lineups = {"actual": fm.actual_lineup(match), "greedy": fm.greedy_lineup(times),
               "fatigue_greedy": fm.fatigue_greedy_lineup(times, fixed=fm.fixed_swims(match)),
               "rollout": ro.rollout_lineup(match, times), "mcts": mcts_lineup(match, times, iterations=1000)}
    scorer = ro.EventScorer(match, times, 5000, seed=12345)
    pts = ro.evaluate(lineups, match, times, scorer=scorer)
    extra = {n: ({k: float(v.mean()) for k, v in scorer.relays_skins.points(l).items()} if score else None)
             for n, l in lineups.items()}
    return match, setting, {k: float(v.mean()) for k, v in pts.items()}, extra, lineups


if __name__ == "__main__":
    fm.FIFTY_FATIGUE_FRACTION = None
    print("Fixed swims (Stanford men's actual relay legs, Skins rounds, Super Skins legs), minutes from meet start")
    for match in fm.MATCHES:
        print(f"\n=== {match} ===")
        for minute, s, label, _ in fm.fixed_swims(match):
            print(f"  {minute:6.1f}  {s:<26} {label}")
    print("\nMen's individual events start at: " + ", ".join(
        f"{e} {fm.EVENT_START_MIN[('men', e)]:.0f}" for e in fm.MEN_INDIVIDUAL_EVENTS))

    jobs = [(m, s) for m in fm.MATCHES for s in SETTINGS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        out = list(pool.map(run, *zip(*jobs)))
    res = {(m, s): (p, e, l) for m, s, p, e, l in out}

    print(f"\nStanford men's points, 5,000 fresh draws (3% fatigue per 100 x (distance/100)^{fm.FATIGUE_DISTANCE_EXP}, half-life 10 min)")
    for match in fm.MATCHES:
        print(f"\n=== {match} (real men's total {REAL_MEN_TOTAL[match]}; "
              f"real relay / Skins / Super Skins {REAL_EXTRA[match]}) ===")
        print(f"{'lineup':<19}" + "".join(f"{s:>17}" for s in SETTINGS))
        for n in NAMES:
            print(f"{LABEL[n]:<19}" + "".join(f"{res[(match, s)][0][n]:17.1f}" for s in SETTINGS))
        print(f"{'MCTS - coaches':<19}" + "".join(
            f"{res[(match, s)][0]['mcts'] - res[(match, s)][0]['actual']:+17.1f}" for s in SETTINGS))
        for s in list(SETTINGS)[1:]:
            e = res[(match, s)][1]
            print(f"  {s}: relay / Skins / Super Skins  coaches "
                  + " / ".join(f"{e['actual'][k]:.1f}" for k in ("4x50 Free Relay", "Skins", "Super Skins"))
                  + "   MCTS " + " / ".join(f"{e['mcts'][k]:.1f}" for k in ("4x50 Free Relay", "Skins", "Super Skins")))

    print("\nFatigue the fixed swims add to each lineup's individual races (default), and planner changes")
    fm.FIFTY_FATIGUE_FRACTION = None
    for match in fm.MATCHES:
        print(f"\n=== {match} ===")
        fixed = fm.fixed_swims(match)
        lineups = res[(match, MAIN)][2]
        for n in NAMES:
            with_f, without = fm.fatigue_penalties(lineups[n], fixed=fixed), fm.fatigue_penalties(lineups[n])
            extra = [(e, s, with_f[k][s] - without[k][s])
                     for k, (e, pair) in enumerate(zip(fm.MEN_INDIVIDUAL_EVENTS, lineups[n])) for s in pair]
            hit = [f"{s.split()[-1]} {e} +{x:.1%}" for e, s, x in extra if x >= 0.005]
            print(f"  {LABEL[n]:<19} total +{sum(x for _, _, x in extra):.1%}  | {'; '.join(hit) or 'none >= 0.5%'}")
        for n in ["fatigue_greedy", "rollout", "mcts"]:
            old, new = res[(match, "individual only")][2][n], lineups[n]
            diff = [f"{e}: {' & '.join(o)} → {' & '.join(w)}" for e, o, w in zip(fm.MEN_INDIVIDUAL_EVENTS, old, new)
                    if set(o) != set(w)]
            print(f"  {LABEL[n]} changes vs individual only: {'; '.join(diff) or 'none'}")
