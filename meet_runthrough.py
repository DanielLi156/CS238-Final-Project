"""Meet run-throughs for the final lineups (full model, MCTS plan + best response).

For each of Stanford's three meets:
  1. Expected points per event (5,000 fresh draws, the actual Skins stroke), for the final
     lineup and the coaches' lineup, next to Stanford's real points in that event.
  2. One complete simulated meet: the draw whose Stanford total is closest to the median.
     In that draw the 4x50 Free Relay is swum, its winner picks the Skins stroke (Stanford:
     its best stroke; an opponent: drawn from the stroke model), Stanford responds (Skins
     entrants + substitutions), and every race is shown lane by lane: time, place, points,
     and the fatigue each Stanford swimmer carries into the race. Skins and Super Skins
     round by round.
  3. A realism check: the coaches' lineup (actual stroke and Skins entrants) simulated vs
     what really happened, per event: real points' position in the simulated distribution.

Reads the plans from full_model_plans.json (written by full_model_report.py); if it is
missing, plans with MCTS here. Writes meet_runthrough_expected.csv,
meet_runthrough_example.csv, meet_runthrough_calibration.csv and meet_runthrough.pdf.
Run: uv run python meet_runthrough.py (about 1 minute with saved plans).
"""
import json
import os
import textwrap
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from csl_rules import (
    ELIMINATION_ROUNDS, INDIVIDUAL_POINTS, JACKPOT, RELAY_POINTS, SKINS_JACKPOT, jackpot_threshold,
    score_race_batch,
)
import first_model as fm
import full_model as F
import skins_strokes as ss_mod

PLANS_FILE = "full_model_plans.json"
N_EVAL, EVAL_SEED, STROKE_SEED = 5000, 12345, 2026
MEET_NAME = {"csl_match_3": "Match #3", "csl_match_5": "Match #5", "csl_wild_card": "Wild Card"}
ORDER = F.IND[:3] + ["4x50 Free Relay"] + F.IND[3:F.FIRST_POST] + ["Skins"] + F.IND[F.FIRST_POST:] + ["Super Skins"]
last = lambda s: s.split()[-1]  # noqa: E731


# ---------------------------------------------------------------------------
# Plans (JSON <-> tuples)
# ---------------------------------------------------------------------------
def plan_from_json(p):
    return (tuple(tuple(x) for x in p["lineup"]), tuple(tuple(x) for x in p["free"]), tuple(tuple(x) for x in p["super"]))


def plan_to_json(plan):
    return {"lineup": [list(x) for x in plan[0]], "free": [list(x) for x in plan[1]], "super": [list(x) for x in plan[2]]}


def load_plans(match):
    if os.path.exists(PLANS_FILE):
        d = json.load(open(PLANS_FILE, encoding="utf-8"))
        if match in d:
            return plan_from_json(d[match]["mcts"]), plan_from_json(d[match]["coaches"])
    times = fm.base_times(match)
    free_c, ss_c = F.coaches_relays(match)
    return F.Planner(match, times).mcts(1000), (tuple(fm.actual_lineup(match)), free_c, ss_c)


# ---------------------------------------------------------------------------
# Real Stanford points per event
# ---------------------------------------------------------------------------
def real_points(match):
    c = fm.CSL_DF[(fm.CSL_DF["match"] == match) & (fm.CSL_DF["gender"] == "men") & (fm.CSL_DF["team"] == "Stanford")]
    r = fm.RELAYS_DF[(fm.RELAYS_DF["match"] == match) & (fm.RELAYS_DF["gender"] == "Men") & (fm.RELAYS_DF["team"] == "Stanford")]
    out = {e: float(c.loc[c["event"] == e, "points"].sum()) for e in F.IND}
    out["Skins"] = float(c.loc[c["event"].str.startswith("Skins"), "points"].sum())
    for e in ("4x50 Free Relay", "Super Skins"):
        out[e] = float(pd.to_numeric(r.loc[r["event"] == e, "points"], errors="coerce").fillna(0).sum())
    return out


# ---------------------------------------------------------------------------
# Per-event points and fatigue for one plan + response
# ---------------------------------------------------------------------------
def responses(planner, plan, kind):
    """{stroke: (planning value, entrants, subs, post, sup)}: best response, or the coaches'
    (actual entrants for the actual stroke, their 2 fastest otherwise; no subs)."""
    _, _, start = F.phase_a(plan[0], plan[1], planner.scorer.per_race)
    actual_stroke, actual_pair = F.actual_skins(planner.match)
    out = {}
    for s in ss_mod.STROKES:
        if kind == "best":
            out[s] = F.best_response(planner.scorer, s, plan, start)
        else:
            pair = actual_pair if s == actual_stroke else F.naive_entrants(planner.times, s)
            out[s] = F.best_response(planner.scorer, s, plan, start, max_subs=0, fixed_pair=pair)
    return out


def breakdown(ev, plan, stroke, resp):
    """Per event (meet order): Stanford points per draw, and details for the tables."""
    lineup, free, _ = plan
    _, pair, subs, post, sup2 = resp
    ind_pens, free_pens, start = F.phase_a(lineup, free, ev.per_race)
    sk_pts, reached, post_pens, ss_key = F.post_fatigue(ev, stroke, pair, post, sup2, start)
    full_lineup = list(lineup[:F.FIRST_POST]) + list(post)
    pens = list(ind_pens) + list(post_pens)
    pts, info = {}, {}
    for k, e in enumerate(F.IND):
        pts[e] = ev.individual(k, full_lineup[k], pens[k])
        info[e] = {"swimmers": full_lineup[k], "pens": pens[k]}
    fr_pts, p_win, winner = ev.free_relay(free, free_pens)
    pts["4x50 Free Relay"], info["4x50 Free Relay"] = fr_pts, {"legs": free, "pens": free_pens, "p_win": p_win}
    pts["Skins"], info["Skins"] = sk_pts, {"pair": pair, "start": start, "reached": reached, "stroke": stroke}
    pts["Super Skins"] = ev.super_skins(sup2, ss_key)
    info["Super Skins"] = {"legs": sup2, "pens": ss_key}
    return {e: pts[e] for e in ORDER}, info, winner, subs


def predicted(ev, e, info):
    """Stanford's predicted (no-noise) times with fatigue, as text."""
    t = ev.times
    if e in F.IND:
        return "; ".join(f"{last(s)} {t[s][e] * (1 + info['pens'].get(s, 0)):.2f} (+{info['pens'].get(s, 0):.1%})"
                         for s in info["swimmers"])
    if e == "4x50 Free Relay":
        return "; ".join(f"{'AB'[R]} {sum(t[s]['50 Free'] * (1 + p) for s, p in zip(L, P)) - 3 * ev.gain:.2f}"
                         for R, (L, P) in enumerate(zip(info["legs"], info["pens"])))
    if e == "Skins":
        e50 = ss_mod.event50(info["stroke"])
        return "; ".join(f"{last(s)} {t[s][e50] * (1 + info['start'].get(s, 0)):.2f} (+{info['start'].get(s, 0):.1%}) R1"
                         for s in info["pair"])
    if e == "Super Skins":
        return "; ".join(f"{'AB'[R]} R1 {sum(t[s][m] * (1 + info['pens'][R][0][i]) for i, (s, m) in enumerate(zip(L, F.MEDLEY))) - 3 * ev.gain:.2f}"
                         for R, L in enumerate(info["legs"]))
    return ""


# ---------------------------------------------------------------------------
# One simulated meet, lane by lane (draw i of the evaluation scorer)
# ---------------------------------------------------------------------------
def opponent_names(match, stroke):
    rel = fm.RELAYS_DF[(fm.RELAYS_DF["match"] == match) & (fm.RELAYS_DF["gender"] == "Men") & (fm.RELAYS_DF["team"] != "Stanford")]
    legs = lambda r: "-".join(last(x) for x in (r["leg 1"], r["leg 2"], r["leg 3"], r["leg 4"]))  # noqa: E731
    free = [legs(r) for _, r in rel[rel["event"] == "4x50 Free Relay"].iterrows()]
    ss = [f"{relay}: " + legs(g[g["round"] == g["round"].min()].iloc[0])
          for (team, relay), g in rel[rel["event"] == "Super Skins"].groupby(["team", "relay"])]
    if stroke == F.actual_skins(match)[0]:
        sk = fm.CSL_DF[(fm.CSL_DF["match"] == match) & (fm.CSL_DF["gender"] == "men")
                       & fm.CSL_DF["event"].str.startswith("Skins") & (fm.CSL_DF["team"] != "Stanford")]
        skins = [s for (_, s), _ in sk.groupby(["team", "swimmer name"])]
    else:
        skins = [s for team in sorted(set(rel["team"])) for s, _ in ss_mod.best_two(match, "men", team, stroke)]
    return free, skins, ss


def _race_rows(entries, table, threshold, **extra):
    """entries: [(team, name, time or nan, fatigue or None)] -> rows with place and points."""
    teams = [e[0] for e in entries]
    t = np.array([[e[2] for e in entries]], dtype=float)
    pts = score_race_batch(teams, t, table, threshold)[0]
    order = np.argsort(np.where(np.isnan(t[0]), np.inf, t[0]), kind="stable")
    rows = []
    for place, i in enumerate(order, 1):
        team, name, tm, fat = entries[i]
        rows.append({**extra, "place": place if not np.isnan(tm) else "DQ", "team": team, "swimmer": name,
                     "time": None if np.isnan(tm) else round(float(tm), 2), "points": round(float(pts[i]), 2),
                     "fatigue": None if fat is None else round(fat, 4)})
    return rows


def example_meet(ev, plan, stroke, resp, i):
    """Every race of draw i, as rows (event, round, place, team, swimmer, time, points, fatigue)."""
    match, t = ev.match, ev.times
    _, info, _, _ = breakdown(ev, plan, stroke, resp)
    free_names, skins_names, ss_names = opponent_names(match, stroke)
    rows = []
    for e in ORDER:
        if e in F.IND:
            k = F.IND.index(e)
            ent = [("Stanford", s, t[s][e] * (1 + info[e]["pens"].get(s, 0)) * ev.ind.noise[(k, s)][i], info[e]["pens"].get(s, 0))
                   for s in info[e]["swimmers"]]
            ent += [(team, s, np.nan if x is None else x[i], None) for team, s, x in ev.ind.opponents[k]]
            rows += _race_rows(ent, INDIVIDUAL_POINTS, jackpot_threshold(fm.MEN_INDIVIDUAL_EVENT_OBJS[k]), event=e, round="")
        elif e == "4x50 Free Relay":
            d = info[e]
            ent = [("Stanford", f"{'AB'[R]}: " + "-".join(map(last, L)),
                    sum(t[s]["50 Free"] * (1 + p) * ev.free_noise[s][i] for s, p in zip(L, P)) - 3 * ev.gain, max(P))
                   for R, (L, P) in enumerate(zip(d["legs"], d["pens"]))]
            ent += [(team, nm, x[i], None) for (team, x), nm in zip(ev.free_opp, free_names)]
            rows += _race_rows(ent, RELAY_POINTS, JACKPOT["4x50 Free Relay"][0], event=e, round="")
        elif e == "Skins":
            d = info[e]
            stan = []
            for s in d["pair"]:
                f, tl, per_round = d["start"].get(s, 0.0), F.T_SKINS, []
                for r in range(4):
                    m = fm.round_start("Skins", r + 1)
                    f *= F._decay(m - tl)
                    per_round.append((t[s][ss_mod.event50(stroke)] * (1 + f) * ev.skins_noise[(stroke, s, r)][i], f))
                    f, tl = f + ev.per_race * ev.fifty, m
                stan.append(("Stanford", s, per_round))
            opp = [(team, nm, [(x[r][i], None) for r in range(4)]) for (team, x), nm in zip(ev.skins_opp[stroke], skins_names)]
            rows += _elimination_rows(stan + opp, INDIVIDUAL_POINTS, SKINS_JACKPOT[stroke][0], f"Skins 50 {stroke.capitalize()}")
        else:
            d = info[e]
            stan = [("Stanford", f"{'AB'[R]}: " + "-".join(map(last, L)),
                     [(sum(t[s][m] * (1 + d["pens"][R][r][j]) * ev.ss_noise[(s, m, r)][i] for j, (s, m) in enumerate(zip(L, F.MEDLEY)))
                       - 3 * ev.gain, max(d["pens"][R][r])) for r in range(4)])
                    for R, L in enumerate(d["legs"])]
            opp = [(team, nm, [(x[r][i], None) for r in range(4)]) for (team, x), nm in zip(ev.ss_opp, ss_names)]
            rows += _elimination_rows(stan + opp, RELAY_POINTS, JACKPOT["Super Skins"][0], "Super Skins")
    return rows


def _elimination_rows(entries, table, threshold, event):
    rows, alive = [], [True] * len(entries)
    for r, (paid, advance) in enumerate(ELIMINATION_ROUNDS):
        ent = [(team, nm, rounds[r][0], rounds[r][1]) for (team, nm, rounds), a in zip(entries, alive) if a]
        idx = [j for j, a in enumerate(alive) if a]
        rr = _race_rows(ent, table[:paid], threshold, event=event, round=r + 1)
        rows += rr
        keep = {(x["team"], x["swimmer"]) for x in rr[:advance] if x["place"] != "DQ"}
        for j in idx:
            alive[j] = (entries[j][0], entries[j][1]) in keep
    return rows


# ---------------------------------------------------------------------------
# One meet
# ---------------------------------------------------------------------------
def run(match):
    times = fm.base_times(match)
    planner = F.Planner(match, times)
    ev = F.FullScorer(match, times, N_EVAL, seed=EVAL_SEED)
    final, coaches = load_plans(match)
    actual_stroke, _ = F.actual_skins(match)
    real = real_points(match)
    out = {"match": match, "real": real, "plans": {"final": final, "coaches": coaches}, "expected": {}, "resp": {}}
    for name, plan, kind in [("final", final, "best"), ("coaches", coaches, "coaches")]:
        resp = responses(planner, plan, kind)
        out["resp"][name] = {s: (r[1], r[2]) for s, r in resp.items()}
        pts, info, winner, _ = breakdown(ev, plan, actual_stroke, resp[actual_stroke])
        out["expected"][name] = {e: {"mean": float(x.mean()), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
                                     "pred": predicted(ev, e, info[e]), "arr": x} for e, x in pts.items()}
        out["expected"][name]["_p_win_relay"] = info["4x50 Free Relay"]["p_win"]
        out["expected"][name]["_skins"] = " & ".join(map(last, info["Skins"]["pair"]))
        if name == "final":
            # The simulated meet: relay winner per draw -> stroke -> Stanford's total in that draw
            choice = max(ss_mod.STROKES, key=lambda s: resp[s][0])
            rng = np.random.default_rng(STROKE_SEED)
            strokes = []
            for w in winner:
                if w == "Stanford":
                    strokes.append(choice)
                else:
                    p = planner.p_stroke[w]
                    strokes.append(ss_mod.STROKES[rng.choice(4, p=[p[s] for s in ss_mod.STROKES])])
            per_stroke = {s: breakdown(ev, plan, s, resp[s])[0] for s in ss_mod.STROKES}
            total = np.array([sum(per_stroke[s][e][i] for e in ORDER) for i, s in enumerate(strokes)])
            i = int(np.argmin(np.abs(total - np.median(total))))
            out["example"] = {"draw": i, "stroke": strokes[i], "winner": winner[i], "total": float(total[i]),
                              "median": float(np.median(total)), "p10": float(np.percentile(total, 10)),
                              "p90": float(np.percentile(total, 90)),
                              "rows": example_meet(ev, plan, strokes[i], resp[strokes[i]], i),
                              "entrants": resp[strokes[i]][1], "subs": resp[strokes[i]][2]}
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def sub_text(mv):
    if mv[0] == "ind":
        _, j, x, y = mv
        return f"{last(y)} for {last(x)} in the {F.IND[F.FIRST_POST + j]}"
    _, R, i, x, y = mv
    return f"{last(y)} for {last(x)} on Super Skins {'AB'[R]} ({F.MEDLEY[i].split()[1].lower()})"


def calibration_rows(res):
    """Coaches' lineup: where Stanford's real points fall in the simulated distribution."""
    rows = []
    rng = np.random.default_rng(0)
    rel = fm.RELAYS_DF[(fm.RELAYS_DF["gender"] == "Men") & (fm.RELAYS_DF["team"] == "Stanford")]
    dsq = {(m, e) for m, e, t in zip(rel["match"], rel["event"], pd.to_numeric(rel["time"], errors="coerce")) if np.isnan(t)}
    for r in res:
        for e in ORDER:
            x = r["expected"]["coaches"][e]["arr"]
            real = r["real"][e]
            pit = float(np.mean(x < real) + rng.uniform() * np.mean(x == real))   # randomized PIT (discrete points)
            rows.append({"match": r["match"], "event": e, "real": real, "sim_mean": round(float(x.mean()), 2),
                         "sim_p10": float(np.percentile(x, 10)), "sim_p90": float(np.percentile(x, 90)),
                         "pit": round(pit, 3), "in_80pct_interval": bool(0.1 <= pit <= 0.9),
                         "stanford_dsq": (r["match"], e) in dsq})
    return pd.DataFrame(rows)


def write_pdf(res, calib, path="meet_runthrough.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def page(title):
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=13, weight="bold")
        return fig

    def table(fig, rect, header, rows, col_w, highlight=None, fs=7):
        ax = fig.add_axes(rect)
        ax.axis("off")
        tb = ax.table(cellText=rows, colLabels=header, colWidths=col_w, loc="upper center", cellLoc="left")
        tb.auto_set_font_size(False)
        tb.set_fontsize(fs)
        tb.scale(1, 1.25)
        for (ri, ci), cell in tb.get_celld().items():
            cell.set_linewidth(0.3)
            if ri == 0:
                cell.set_facecolor("#e8e8e8")
                cell.set_text_props(weight="bold")
            elif highlight and highlight(ri - 1):
                cell.set_facecolor("#fde9d9")
        return ax

    with PdfPages(path) as pdf:
        # Realism check
        fig = page("How realistic is the simulator? Coaches' lineup simulated vs what really happened")
        txt = ("Each meet is simulated 5,000 times with the coaches' actual lineup, relays, Skins stroke and entrants.\n"
               "PIT = share of simulated outcomes below the real points (0.5 = typical; near 0 = the model\n"
               "was too optimistic; near 1 = too pessimistic). A well-calibrated simulator has ~80% of events\n"
               f"inside the 10-90% range. Here: {calib['in_80pct_interval'].mean():.0%} of {len(calib)} event-meets.\n"
               f"Calibration: fatigue {fm.FATIGUE_PER_RACE:.1%} per 100 x (distance/100)^{fm.FATIGUE_DISTANCE_EXP}, "
               f"half-life {fm.FATIGUE_HALF_LIFE_MIN:.0f} min.\n"
               f"Noise: Stanford {fm.STANFORD_NOISE:.1%} per swim x {fm.SWIMMER_DAY_NOISE:.1%} swimmer-day form (shared by a "
               f"swimmer's swims); opponents {fm.OPPONENT_NOISE:.1%}.\n"
               "Stanford relays that were DSQ'd in reality are swum in the simulation.")
        fig.text(0.06, 0.93, txt, va="top", fontsize=8.5)
        rows = []
        for r in res:
            c = calib[calib["match"] == r["match"]]
            for cat, evs in [("Individual", F.IND), ("4x50 Free Relay", ["4x50 Free Relay"]), ("Skins", ["Skins"]),
                             ("Super Skins", ["Super Skins"])]:
                x = c[c["event"].isin(evs)]
                arr = sum(r["expected"]["coaches"][e]["arr"] for e in evs)
                rows.append([MEET_NAME[r["match"]], cat, f"{x['real'].sum():.1f}", f"{arr.mean():.1f}",
                             f"{np.percentile(arr, 10):.0f}-{np.percentile(arr, 90):.0f}"])
            arr = sum(r["expected"]["coaches"][e]["arr"] for e in ORDER)
            rows.append([MEET_NAME[r["match"]], "TOTAL", f"{sum(r['real'].values()):.1f}", f"{arr.mean():.1f}",
                         f"{np.percentile(arr, 10):.0f}-{np.percentile(arr, 90):.0f}"])
        table(fig, [0.06, 0.45, 0.88, 0.4], ["Meet", "Points from", "Real", "Simulated mean", "Simulated 10-90%"], rows,
              [0.15, 0.25, 0.15, 0.2, 0.25], highlight=lambda i: rows[i][1] == "TOTAL", fs=8)
        bad = calib[~calib["in_80pct_interval"]].sort_values("pit")
        lines = [f"{MEET_NAME[m]} {e}: real {rl:g}, simulated mean {sm:.1f} (PIT {p:.2f})" + ("  [a Stanford relay was DSQ'd]" if q else "")
                 for m, e, rl, sm, p, q in zip(bad["match"], bad["event"], bad["real"], bad["sim_mean"], bad["pit"], bad["stanford_dsq"])]
        fig.text(0.06, 0.42, "Events outside the simulated 10-90% range:\n" + "\n".join(lines[:28]), va="top", fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        for r in res:
            m = MEET_NAME[r["match"]]
            fin, coa = r["expected"]["final"], r["expected"]["coaches"]
            actual_stroke, _ = F.actual_skins(r["match"])
            # Page 1: plan and expected points
            fig = page(f"{m}: final lineup (full model, MCTS) vs coaches, expected points")
            plan = r["plans"]["final"]
            lines = ["Night-before plan:"]
            lines += [f"   {e}: {' & '.join(map(last, p))}" for e, p in zip(F.IND, plan[0])]
            lines += [f"   4x50 Free Relay A: {' - '.join(map(last, plan[1][0]))};  B: {' - '.join(map(last, plan[1][1]))}",
                      f"   Super Skins (back-breast-fly-free) A: {' - '.join(map(last, plan[2][0]))};  B: {' - '.join(map(last, plan[2][1]))}",
                      "Response once the Skins stroke is known (entrants; substitutions):"]
            for s, (pair, subs) in r["resp"]["final"].items():
                lines.append(f"   {s}: Skins {' & '.join(map(last, pair))}; " + ("; ".join(map(sub_text, subs)) or "no subs"))
            pw = fin["_p_win_relay"]
            lines.append(f"P(win 4x50 Free Relay): " + ", ".join(f"{t} {p:.0%}" for t, p in pw.items())
                         + f"   (coaches' relays: Stanford {coa['_p_win_relay'].get('Stanford', 0):.0%})")
            lines = [w for ln in lines for w in textwrap.wrap(ln, 118, subsequent_indent="      ")]
            fig.text(0.05, 0.94, "\n".join(lines), va="top", fontsize=7.5, family="monospace")
            rows = []
            for e in ORDER:
                f_, c_ = fin[e], coa[e]
                rows.append([e if e != "Skins" else f"Skins ({actual_stroke})", f_["pred"][:62], f"{f_['mean']:.1f}",
                             f"{c_['mean']:.1f}", f"{r['real'][e]:g}"])
            tf, tc = sum(fin[e]["mean"] for e in ORDER), sum(coa[e]["mean"] for e in ORDER)
            rows.append(["TOTAL", "", f"{tf:.1f}", f"{tc:.1f}", f"{sum(r['real'].values()):g}"])
            fig.text(0.05, 0.585, f"Expected Stanford points per event, actual Skins stroke ({actual_stroke}); 5,000 simulated meets. "
                     "Predicted times include fatigue (+x%).", fontsize=7.5)
            table(fig, [0.04, 0.03, 0.92, 0.545], ["Event", "Final lineup: predicted times (fatigue)", "Final", "Coaches", "Real"],
                  rows, [0.15, 0.55, 0.1, 0.1, 0.1], highlight=lambda i: rows[i][0] == "TOTAL", fs=6.5)
            pdf.savefig(fig)
            plt.close(fig)
            # Pages 2+: the simulated meet
            ex = r["example"]
            df = pd.DataFrame(ex["rows"])
            groups = [(e, rd, g) for (e, rd), g in df.groupby(["event", "round"], sort=False)]
            head = (f"{m}: one simulated meet (the draw nearest the median Stanford total: {ex['total']:.1f}; "
                    f"10-90% of meets {ex['p10']:.0f}-{ex['p90']:.0f})\n"
                    f"4x50 Free Relay won by {ex['winner']} -> Skins stroke: {ex['stroke']}. Stanford's response: Skins "
                    f"{' & '.join(map(last, ex['entrants']))}; " + ("; ".join(map(sub_text, ex["subs"])) or "no subs")
                    + ". Shaded = Stanford. Fatigue = % slower from earlier swims.")
            per_page = 6
            for pi in range(0, len(groups), per_page):
                fig = page(f"{m}: simulated meet ({pi // per_page + 1}/{-(-len(groups) // per_page)})")
                fig.text(0.05, 0.945, "\n".join(textwrap.wrap(head, 150)), va="top", fontsize=7)
                for j, (e, rd, g) in enumerate(groups[pi:pi + per_page]):
                    y = 0.885 - (j // 2) * 0.295
                    x = 0.03 + (j % 2) * 0.485
                    title = f"{e}" + (f" - round {rd}" if rd != "" else "")
                    fig.text(x, y, title, fontsize=8, weight="bold")
                    rows = [[str(p), t, sw[:46], "" if tm is None or pd.isna(tm) else f"{tm:.2f}", f"{pt:g}",
                             "" if fat is None or pd.isna(fat) else f"+{fat:.1%}"]
                            for p, t, sw, tm, pt, fat in zip(g["place"], g["team"], g["swimmer"], g["time"], g["points"], g["fatigue"])]
                    teams = list(g["team"])
                    table(fig, [x, y - 0.27, 0.47, 0.26], ["Pl", "Team", "Swimmer / relay", "Time", "Pts", "Fat."], rows,
                          [0.05, 0.14, 0.53, 0.1, 0.07, 0.11], highlight=lambda i, teams=teams: teams[i] == "Stanford", fs=5.8)
                pdf.savefig(fig)
                plt.close(fig)


def main():
    with ProcessPoolExecutor(max_workers=len(fm.MATCHES)) as pool:
        res = list(pool.map(run, fm.MATCHES))
    rows = []
    for r in res:
        for name in ("final", "coaches"):
            for e in ORDER:
                x = r["expected"][name][e]
                rows.append({"match": r["match"], "lineup": name, "event": e, "stanford_entries_predicted": x["pred"],
                             "expected_points": round(x["mean"], 2), "p10": x["p10"], "p90": x["p90"],
                             "real_points_coaches": r["real"][e]})
    pd.DataFrame(rows).to_csv("meet_runthrough_expected.csv", index=False)
    ex = []
    for r in res:
        e = r["example"]
        for row in e["rows"]:
            ex.append({"match": r["match"], "draw": e["draw"], "skins_stroke": e["stroke"], **row})
    pd.DataFrame(ex).to_csv("meet_runthrough_example.csv", index=False)
    calib = calibration_rows(res)
    calib.to_csv("meet_runthrough_calibration.csv", index=False)
    write_pdf(res, calib)

    for r in res:
        fin, coa = r["expected"]["final"], r["expected"]["coaches"]
        print(f"{MEET_NAME[r['match']]}: final {sum(fin[e]['mean'] for e in ORDER):.1f}, coaches "
              f"{sum(coa[e]['mean'] for e in ORDER):.1f}, real {sum(r['real'].values()):.1f}; example meet: "
              f"{r['example']['winner']} won the relay, stroke {r['example']['stroke']}, Stanford {r['example']['total']:.1f}")
    print(f"Realism (coaches' lineup): {calib['in_80pct_interval'].mean():.0%} of {len(calib)} event-meets inside the "
          f"simulated 10-90% range; mean PIT {calib['pit'].mean():.2f}")
    print("Saved meet_runthrough_expected.csv, meet_runthrough_example.csv, meet_runthrough_calibration.csv, meet_runthrough.pdf")


if __name__ == "__main__":
    main()
