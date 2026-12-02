"""Evaluate the full model (relays, Super Skins, Skins response and substitutions).

For each meet and stroke-model temperature (fitted, 0 = always the strongest stroke, 50 =
softer), on the same 5,000 fresh draws per meet:
  1 coaches          : actual individual events, relays, Skins entrants; no subs
  2 coaches + react  : the coaches' lineup and relays + Stanford's best Skins entrants and subs
  3 old MCTS         : MCTS individual events (previous model, which planned with the actual
                       relay / Skins swims); coaches' relays and Skins entrants; no subs
  4 full MCTS        : MCTS-planned individual events + relays + Super Skins, planning with the
                       stroke model and subs, + best response
  also greedy and rollout under the full model.
Scored (a) on the actual stroke of each meet, (b) averaged over the stroke model (relay
winner simulated per draw). Writes full_model_results.csv and full_model_plans.md.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import first_model as fm
import full_model as F
import skins_strokes as ss_mod

TEMPS = {"fitted": None, "sharp (T=0)": 0.0, "soft (T=50)": 50.0}
MCTS_ITERATIONS = 1000
LABEL = {"coaches": "1 Coaches", "coaches_react": "2 Coaches + best response", "old_mcts": "3 Old MCTS (indiv. only)",
         "greedy": "Greedy (full)", "rollout": "Rollout (full)", "mcts": "4 MCTS (full)"}


def run(match, tlabel):
    from mcts import mcts_lineup
    times = fm.base_times(match)
    planner = F.Planner(match, times, temp=TEMPS[tlabel])
    ev = F.FullScorer(match, times, 5000, seed=12345)
    free_c, ss_c = F.coaches_relays(match)
    coaches = (tuple(fm.actual_lineup(match)), free_c, ss_c)
    timing = {}
    t0 = time.time()
    old = (tuple(tuple(p) for p in mcts_lineup(match, times, iterations=MCTS_ITERATIONS)), free_c, ss_c)
    timing["old_mcts"] = time.time() - t0
    plans = {"coaches": (coaches, "coaches"), "coaches_react": (coaches, "best"), "old_mcts": (old, "coaches")}
    for name, fn in [("greedy", planner.greedy), ("rollout", planner.rollout),
                     ("mcts", lambda: planner.mcts(MCTS_ITERATIONS))]:
        t0 = time.time()
        plans[name] = (fn(), "best")
        timing[name] = time.time() - t0
    out = {}
    for name, (plan, resp) in plans.items():
        a, b, responses = F.evaluate(plan, resp, planner, ev, planner.p_stroke)
        out[name] = {"a": a, "b": b, "plan": plan, "responses": responses,
                     "planning_value": planner.leaf_value(plan) if resp == "best" else None}
    return match, tlabel, out, timing, {t: dict(p) for t, p in planner.p_stroke.items()}


def main():
    jobs = [(m, t) for t in TEMPS for m in fm.MATCHES]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
        results = list(pool.map(run, *zip(*jobs)))
    best_t, choices, ll = ss_mod.fit_temperature()
    print(f"Stroke model: fitted T = {best_t}; predicted top stroke matches "
          f"{int(choices['match_top'].sum())} of {len(choices)} real Skins choices")

    rows, md = [], ["# Full model: example plans and responses (fitted stroke model)\n"]
    for match, tlabel, out, timing, p_stroke in results:
        stroke, pair = F.actual_skins(match)
        for name, r in out.items():
            gain_sd = lambda x, y: (x - y).std() / np.sqrt(len(x))  # noqa: E731
            rows.append({"match": match, "temperature": tlabel, "lineup": name,
                         "actual_stroke": r["a"].mean(), "stroke_model": r["b"].mean(),
                         "minus_coaches_actual": (r["a"] - out["coaches"]["a"]).mean(),
                         "minus_coaches_model": (r["b"] - out["coaches"]["b"]).mean(),
                         "se_vs_coaches_model": gain_sd(r["b"], out["coaches"]["b"]),
                         "planning_value": r["planning_value"], "seconds": timing.get(name)})
        if tlabel != "fitted":
            continue
        md.append(f"\n## {match} (actual stroke: {stroke}; coaches' entrants {' & '.join(pair)})\n")
        md.append("P(stroke | team wins the relay): " + "; ".join(
            f"{t} " + ", ".join(f"{s} {p[s]:.2f}" for s in ss_mod.STROKES) for t, p in p_stroke.items()) + "\n")
        for name in ["coaches", "mcts"]:
            plan = out[name]["plan"]
            f = F.fmt_plan(plan)
            md.append(f"\n### {LABEL[name]}\n")
            md.append("- Individual: " + "; ".join(f"{e} {p}" for e, p in f["individual"].items()))
            md.append(f"- 4x50 Free Relay: A {f['4x50 Free Relay'][0]}; B {f['4x50 Free Relay'][1]}")
            md.append(f"- Super Skins (back-breast-fly-free): A {f['Super Skins'][0]}; B {f['Super Skins'][1]}")
            if name == "mcts":
                for s, (entrants, subs) in out[name]["responses"].items():
                    sub_txt = "; ".join(_sub_text(mv, plan) for mv in subs) or "no subs"
                    md.append(f"- If {s}: Skins {' & '.join(x.split()[-1] for x in entrants)}; {sub_txt}")
        react = out["coaches_react"]["responses"]
        md.append("\n### 2 Coaches' lineup + best response\n")
        for s, (entrants, subs) in react.items():
            sub_txt = "; ".join(_sub_text(mv, out["coaches"]["plan"]) for mv in subs) or "no subs"
            md.append(f"- If {s}: Skins {' & '.join(x.split()[-1] for x in entrants)}; {sub_txt}")
    df = pd.DataFrame(rows)
    df.to_csv("full_model_results.csv", index=False)
    # Final plans (fitted stroke model) for meet_runthrough.py
    from meet_runthrough import plan_to_json
    json.dump({match: {n: plan_to_json(out[n]["plan"]) for n in ("coaches", "mcts", "rollout", "greedy")}
               for match, tlabel, out, _, _ in results if tlabel == "fitted"},
              open("full_model_plans.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("full_model_plans.md", "w", encoding="utf-8").write("\n".join(md) + "\n")

    pd.set_option("display.width", 200)
    for tlabel in TEMPS:
        d = df[df["temperature"] == tlabel]
        print(f"\n=== stroke model {tlabel}: Stanford men's points, 5,000 fresh draws ===")
        for match in fm.MATCHES:
            x = d[d["match"] == match].set_index("lineup")
            print(f"\n{match}")
            print(f"{'lineup':<28} {'actual stroke':>14} {'stroke model':>13} {'vs coaches (a)':>15} {'vs coaches (b)':>15} {'plan value':>11} {'time s':>7}")
            for n in LABEL:
                r = x.loc[n]
                pv = "" if pd.isna(r["planning_value"]) else f"{r['planning_value']:.1f}"
                tm = "" if pd.isna(r["seconds"]) else f"{r['seconds']:.0f}"
                print(f"{LABEL[n]:<28} {r['actual_stroke']:14.1f} {r['stroke_model']:13.1f} {r['minus_coaches_actual']:+15.1f} "
                      f"{r['minus_coaches_model']:+15.1f} {pv:>11} {tm:>7}")
            g = lambda a, b, c: x.loc[a, c] - x.loc[b, c]  # noqa: E731
            print(f"  gains (a / b): 2-1 {g('coaches_react', 'coaches', 'actual_stroke'):+.1f} / {g('coaches_react', 'coaches', 'stroke_model'):+.1f}; "
                  f"4-3 {g('mcts', 'old_mcts', 'actual_stroke'):+.1f} / {g('mcts', 'old_mcts', 'stroke_model'):+.1f}; "
                  f"4-1 {g('mcts', 'coaches', 'actual_stroke'):+.1f} / {g('mcts', 'coaches', 'stroke_model'):+.1f}")
    print("\nSaved full_model_results.csv and full_model_plans.md")


def _sub_text(mv, plan):
    last = lambda s: s.split()[-1]  # noqa: E731
    if mv[0] == "ind":
        _, j, x, y = mv
        return f"sub {last(y)} for {last(x)} in {F.IND[F.FIRST_POST + j]}"
    _, R, i, x, y = mv
    return f"sub {last(y)} for {last(x)} on Super Skins {'AB'[R]} ({F.MEDLEY[i].split()[1].lower()})"


if __name__ == "__main__":
    main()
