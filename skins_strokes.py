"""Skins stroke model: which stroke does the 4x50 Free Relay winner pick?

The rulebook: the school that wins the gender's 4x50 Free Relay picks the Skins stroke
(free, back, breast or fly); the same stroke is used in all four rounds.

Model (all 8 CSL meets, both genders, every team):
  1. Each swimmer's estimated 50 in each stroke, from CSL results only:
       - 50 Free: their CSL 50 Free times;
       - any stroke: their CSL 100 of that stroke x the 50/100 ratio used for Stanford's
         50s (first_model.EVENT_RATIOS, fitted on Stanford's history);
       - their CSL Skins times in that stroke from OTHER meets (no same-meet Skins times).
     Estimate = the fastest of these.
  2. A team's Skins strength in a stroke = its expected Skins points when every team
     enters its 2 best swimmers in that stroke (quick simulation: 4 elimination rounds,
     1% noise, typical round-to-round slowdown, real points table and jackpot).
  3. P(stroke | team wins the relay) = softmax over the 4 strokes of strength / T.
     T is fitted by maximum likelihood on the 16 real CSL Skins choices (the chooser is
     the actual relay winner). The predicted top stroke (argmax strength) does not depend
     on T; its match rate is reported. T -> 0 = always the strongest stroke.
  4. Opponents' counterfactual Skins entrants (strokes they didn't actually swim): each
     team's 2 best swimmers in that stroke by the step-1 estimate.
"""
import functools

import numpy as np
import pandas as pd

from csl_rules import ELIMINATION_ROUNDS, INDIVIDUAL_POINTS, SKINS_JACKPOT, score_race_batch
import first_model as fm
from load_data import load_csl

STROKES = ["free", "back", "breast", "fly"]
ALL_CSL = load_csl(team=None)              # all 8 CSL meets, every team
RELAYS = fm.RELAYS_DF
# Median round-to-round time ratio (same swimmer), all CSL meets (as relays_skins.py)
SKINS_SLOWDOWN = [1.0163, 1.0050, 1.0106]
OUT = 1e6
TEMPERATURE_GRID = [0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 25, 50, 100]


def event50(stroke: str) -> str:
    return f"50 {stroke.capitalize()}"


def ratio_50_100(stroke: str) -> float:
    s = stroke.capitalize()
    return fm.EVENT_RATIOS[(f"50 {s}", f"100 {s}")][0]


def roster(match: str, gender: str, team: str) -> set[str]:
    """Swimmers who swam for `team` (`gender` = 'men'/'women') at `match`: individual
    events, Skins or relay legs."""
    d = ALL_CSL[(ALL_CSL["match"] == match) & (ALL_CSL["gender"] == gender) & (ALL_CSL["team"] == team)]
    names = set(d["swimmer name"])
    r = RELAYS[(RELAYS["match"] == match) & (RELAYS["gender"].str.lower() == gender) & (RELAYS["team"] == team)]
    for c in ["leg 1", "leg 2", "leg 3", "leg 4"]:
        names |= set(r[c])
    return names


@functools.lru_cache(maxsize=None)
def estimated_50s(match: str, gender: str, team: str) -> dict[str, dict[str, float]]:
    """{swimmer: {stroke: estimated 50}} for one team at one meet (see module docstring)."""
    d = ALL_CSL[(ALL_CSL["gender"] == gender) & (ALL_CSL["team"] == team) & ALL_CSL["time"].notna()]
    out: dict[str, dict[str, float]] = {}
    for s in roster(match, gender, team):
        mine = d[d["swimmer name"] == s]
        est = {}
        for stroke in STROKES:
            cands = []
            if stroke == "free":
                cands += mine.loc[mine["event"] == "50 Free", "time"].tolist()
            cands += (mine.loc[mine["event"] == f"100 {stroke.capitalize()}", "time"] * ratio_50_100(stroke)).tolist()
            sk = mine[mine["event"].str.startswith(f"Skins 50 {stroke.capitalize()}") & (mine["match"] != match)]
            cands += sk["time"].tolist()
            if cands:
                est[stroke] = float(min(cands))
        if est:
            out[s] = est
    return out


def teams_at(match: str, gender: str) -> list[str]:
    return sorted(ALL_CSL[(ALL_CSL["match"] == match) & (ALL_CSL["gender"] == gender)]["team"].unique())


def best_two(match: str, gender: str, team: str, stroke: str) -> list[tuple[str, float]]:
    est = estimated_50s(match, gender, team)
    have = sorted(((s, e[stroke]) for s, e in est.items() if stroke in e), key=lambda x: x[1])
    return have[:2]


def eliminate(teams: list[str], round_times: list[np.ndarray], threshold: float, table=INDIVIDUAL_POINTS):
    """Simulate 4 elimination rounds. round_times[r]: (n, E) times in round r (NaN = DSQ).
    Returns (points per entry summed over rounds (n, E), alive matrix per round [(n, E)])."""
    n, e = round_times[0].shape
    alive = np.ones((n, e), dtype=bool)
    total = np.zeros((n, e))
    alive_by_round = []
    for r, (paid, advance) in enumerate(ELIMINATION_ROUNDS):
        alive_by_round.append(alive.copy())
        t = np.where(alive, round_times[r], OUT)
        total += score_race_batch(teams, t, table[:paid], threshold)
        order = np.argsort(np.where(np.isnan(t), np.inf, t), axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(e)[None, :].repeat(n, 0), axis=1)
        alive = alive & (rank < advance)
    return total, alive_by_round


@functools.lru_cache(maxsize=None)
def strengths(match: str, gender: str, n: int = 2000, seed: int = 0) -> dict[str, dict[str, float]]:
    """{team: {stroke: expected Skins points with every team's 2 best in that stroke}}."""
    rng = np.random.default_rng(seed)
    gi = 0 if gender == "men" else 1
    out = {t: {} for t in teams_at(match, gender)}
    for stroke in STROKES:
        teams, bases = [], []
        for team in out:
            for _, b in best_two(match, gender, team, stroke):
                teams.append(team)
                bases.append(b)
        if not teams:
            continue
        bases = np.array(bases)
        slow = np.cumprod([1.0] + SKINS_SLOWDOWN)
        rt = [bases[None, :] * slow[r] * (1 + rng.normal(0, 0.01, (n, len(bases)))) for r in range(4)]
        pts, _ = eliminate(teams, rt, SKINS_JACKPOT[stroke][gi])
        for team in out:
            out[team][stroke] = float(pts[:, [i for i, t in enumerate(teams) if t == team]].sum(1).mean())
    return out


def softmax_probs(strength: dict[str, float], temperature: float) -> dict[str, float]:
    """P(stroke) = softmax(strength / T); T = 0 means always the strongest (ties split)."""
    v = np.array([strength.get(s, 0.0) for s in STROKES])
    if temperature == 0:
        p = (v == v.max()).astype(float)
    else:
        z = (v - v.max()) / temperature
        p = np.exp(z)
    p /= p.sum()
    return dict(zip(STROKES, p))


def real_choices() -> list[dict]:
    """The 16 real Skins choices: (match, gender, chooser = relay winner, stroke)."""
    out = []
    sk = ALL_CSL[ALL_CSL["event"].str.startswith("Skins")]
    for (match, gender), g in sk.groupby(["match", "gender"]):
        stroke = g["event"].iloc[0].split()[2].lower()
        fr = RELAYS[(RELAYS["match"] == match) & (RELAYS["gender"].str.lower() == gender)
                    & (RELAYS["event"] == "4x50 Free Relay") & (RELAYS["place"] == 1)]
        out.append({"match": match, "gender": gender, "chooser": fr["team"].iloc[0], "stroke": stroke})
    return out


@functools.lru_cache(maxsize=None)
def fit_temperature() -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """(best T by log-likelihood, per-choice table, log-likelihood per T)."""
    rows = []
    for c in real_choices():
        st = strengths(c["match"], c["gender"])[c["chooser"]]
        top = max(STROKES, key=lambda s: st.get(s, -1))
        rows.append({**c, "predicted_top": top, "match_top": top == c["stroke"],
                     **{f"str_{s}": round(st.get(s, float("nan")), 1) for s in STROKES}})
    choices = pd.DataFrame(rows)
    ll = []
    for t in TEMPERATURE_GRID:
        total = 0.0
        for c in rows:
            p = softmax_probs({s: c[f"str_{s}"] for s in STROKES}, t)[c["stroke"]]
            total += np.log(max(p, 1e-12))
        ll.append({"T": t, "loglik": total})
    ll = pd.DataFrame(ll)
    best = float(ll.loc[ll["loglik"].idxmax(), "T"])
    return best, choices, ll


TEMPERATURE = None  # fitted lazily (fit_temperature); override for sensitivity runs


def temperature() -> float:
    return fit_temperature()[0] if TEMPERATURE is None else TEMPERATURE


def stroke_given_team(match: str, temp: float | None = None) -> dict[str, dict[str, float]]:
    """{team: P(stroke | team wins the men's 4x50 Free Relay)} at `match`."""
    temp = temperature() if temp is None else temp
    return {team: softmax_probs(st, temp) for team, st in strengths(match, "men").items()}


if __name__ == "__main__":
    best, choices, ll = fit_temperature()
    pd.set_option("display.width", 200)
    print(choices.to_string(index=False))
    print(f"\nPredicted top stroke matches {choices['match_top'].sum()} of {len(choices)} real choices")
    print(ll.to_string(index=False))
    print(f"Best T = {best}")
    for m in fm.MATCHES:
        print(f"\n{m}: P(stroke | team)")
        for team, p in stroke_given_team(m).items():
            print(f"  {team:<12} " + "  ".join(f"{s} {p[s]:.2f}" for s in STROKES))
