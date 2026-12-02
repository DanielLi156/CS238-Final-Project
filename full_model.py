"""Full model: Stanford chooses the men's individual events, BOTH 4x50 Free Relays and BOTH
Super Skins relays the night before; during the meet it reacts to the Skins stroke with
its Skins entrants and strategic substitutions.

Meet structure (see CLAUDE.md, "Full model"):
  night before (open-loop plan): 12 individual events (pairs), 4x50 Free Relay A and B
      (legs in order), Super Skins A and B (back / breast / fly / free legs)
  event 8, men's 4x50 Free Relay: simulated; the winner picks the Skins stroke
      opponent wins -> stroke ~ P(stroke | that team) (skins_strokes.py)
      Stanford wins -> Stanford picks the stroke with the highest value of its best response
  closed-loop response once the stroke is known: 2 Skins entrants + up to
      csl_rules.MAX_STRATEGIC_SUBS substitutions in later events (greedy improvement)
The planner never sees the actual stroke or the coaches' relay / Skins choices. Opponents
are fixed to what they actually swam (individual events, both relays, Super Skins); their
Skins entrants are the actual ones for the actual stroke and their 2 best (estimated 50s)
for the other strokes.

Fatigue: everything Stanford swims is on the meet clock (first_model rules: decay with
half-life, a race adds per_race * race_load(event); a 50 adds per_race * fifty_fraction()).
Skins rounds tire a Skins entrant for later events for the rounds they are expected to
reach (rounds where they are still in the race in >= 50% of the draws); inside Skins and
Super Skins, round r carries the fatigue of rounds 1..r-1 (exact: you only swim round r
if you swam the earlier ones).

Leaf value of a full plan (exact expectation over the relay winner and the stroke):
  E[points in events before Skins incl. the free relay]
  + sum_team P(team wins relay) * sum_s P(s | team) * V(s)  +  P(Stanford wins) * max_s V(s)
where V(s) = expected points from Skins to the end (Skins, 5 later individual events,
Super Skins) with the best response to stroke s. Relay noise is independent of the later
events' noise, so this equals the simulated expectation.
"""
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations, product

import numpy as np

from csl_rules import (
    INDIVIDUAL_POINTS, JACKPOT, MAX_INDIVIDUAL_EVENTS, MAX_RELAY_EVENTS, MAX_STRATEGIC_SUBS, RELAY_POINTS,
    SKINS_JACKPOT, score_race_batch,
)
import first_model as fm
from first_model import (
    CSL_DF, EVENT_START_MIN, FATIGUE_PER_RACE, MATCHES, MEN_INDIVIDUAL_EVENTS, RACE_MIN, RELAYS_DF,
    actual_lineup, base_times, greedy_lineup, round_start,
)
from relays_skins import SKINS_ROUND_SLOWDOWN, RelaySkinsScorer, fit_exchange_gain
from rollout import EventScorer
import skins_strokes as ss_mod
from skins_strokes import STROKES, best_two, eliminate, event50

IND = MEN_INDIVIDUAL_EVENTS
N_IND = len(IND)
FIRST_POST = IND.index("200 IM")            # individual events from here on come after Skins
T_SKINS = EVENT_START_MIN[("men", "Skins")]
FREE_START, FREE_LEN = EVENT_START_MIN[("men", "4x50 Free Relay")], RACE_MIN[("men", "4x50 Free Relay")]
SS_LEN = RACE_MIN[("men", "Super Skins")]
MEDLEY = ["50 Back", "50 Breast", "50 Fly", "50 Free"]
KEY = 3                                     # fatigue rounded to 3 decimals (0.1% of a time, << 1% noise) in cache keys
# Decision slots in meet order: individual events (ints), "free" = 4x50 Free Relay, "super" = Super Skins
SLOTS = [0, 1, 2, "free", 3, 4, 5, 6, 7, 8, 9, 10, 11, "super"]
FREE_TOP, SS_TOP, SS_CANDIDATES = 10, 3, 20
SKINS_TOP, SUB_TOP = 4, 4                   # Skins entrant pool; replacement pool per substitution
MCTS_TOP, UCB_C = 6, math.sqrt(2)


def _decay(minutes: float) -> float:
    return 0.5 ** (minutes / fm.FATIGUE_HALF_LIFE_MIN)


# ---------------------------------------------------------------------------
# Plans and candidates
# ---------------------------------------------------------------------------
def relay_order(swimmers, times):
    """Fixed leg order: second fastest leads off, fastest anchors, the others in between."""
    s = sorted(swimmers, key=lambda x: times[x]["50 Free"])
    return (s[1], s[2], s[3], s[0])


def free_candidates(times):
    """4x50 Free Relay (A, B) candidates: fastest 8 by 50 Free split 1-4 / 5-8, plus
    variants that swap one of the 8 for the 9th or 10th fastest (re-split by speed)."""
    pool = sorted([s for s in times if "50 Free" in times[s]], key=lambda s: times[s]["50 Free"])[:FREE_TOP]
    sets = [pool[:8]] + [[x for x in pool[:8] if x != out] + [inn] for out in pool[:8] for inn in pool[8:]]
    out, seen = [], set()
    for st in sets:
        st = sorted(st, key=lambda s: times[s]["50 Free"])
        cand = (relay_order(st[:4], times), relay_order(st[4:], times))
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def ss_candidates(times):
    """Super Skins (A, B) candidates: legs from the SS_TOP fastest per stroke, 8 different
    swimmers; the faster relay (sum of 50s) is A. Best SS_CANDIDATES by total time."""
    for top in (SS_TOP, SS_TOP + 1, SS_TOP + 2):
        pools = [sorted([s for s in times if e in times[s]], key=lambda s: times[s][e])[:top] for e in MEDLEY]
        found = {}
        for pick in product(*[list(permutations(p, 2)) for p in pools]):
            a, b = tuple(x[0] for x in pick), tuple(x[1] for x in pick)
            if len(set(a + b)) < 8:
                continue
            ta = sum(times[s][e] for s, e in zip(a, MEDLEY))
            tb = sum(times[s][e] for s, e in zip(b, MEDLEY))
            if tb < ta:
                a, b, ta, tb = b, a, tb, ta
            found[(a, b)] = ta + tb
        if found:
            return [c for c, _ in sorted(found.items(), key=lambda kv: kv[1])[:SS_CANDIDATES]]
    raise ValueError("no Super Skins candidate")


def coaches_relays(match):
    """Stanford's actual (free A, free B) and (Super Skins A, B) round-1 legs."""
    rel = RELAYS_DF[(RELAYS_DF["match"] == match) & (RELAYS_DF["gender"] == "Men") & (RELAYS_DF["team"] == "Stanford")]
    legs = lambda r: (r["leg 1"], r["leg 2"], r["leg 3"], r["leg 4"])  # noqa: E731
    free = rel[rel["event"] == "4x50 Free Relay"].sort_values("relay")
    sup = rel[(rel["event"] == "Super Skins") & (rel["round"] == 1)].sort_values("relay")
    return tuple(legs(r) for _, r in free.iterrows()), tuple(legs(r) for _, r in sup.iterrows())


def actual_skins(match):
    """(actual stroke, Stanford's actual Skins entrants)."""
    sk = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & CSL_DF["event"].str.startswith("Skins")]
    stroke = sk["event"].iloc[0].split()[2].lower()
    return stroke, tuple(sorted(set(sk.loc[sk["team"] == "Stanford", "swimmer name"])))


# ---------------------------------------------------------------------------
# Scorer: Stanford's points per event on a fixed set of draws (common random numbers)
# ---------------------------------------------------------------------------
class FullScorer:
    def __init__(self, match, times, n_sims=200, seed=0, noise=None, per_race=None):
        per_race = fm.FATIGUE_PER_RACE if per_race is None else per_race
        noise = fm.STANFORD_NOISE if noise is None else noise
        self.match, self.times, self.n, self.per_race = match, times, n_sims, per_race
        self.ind = EventScorer(match, times, n_sims, noise, seed, relays_skins=False)
        rng = np.random.default_rng(seed + 5000)
        nz = lambda: 1 + rng.normal(0, noise, n_sims)  # noqa: E731   predicted times (Stanford, estimated entrants)
        nz_opp = lambda: 1 + rng.normal(0, fm.OPPONENT_NOISE, n_sims)  # noqa: E731   times actually swum
        self.gain = fit_exchange_gain(per_race)
        self.fifty = fm.fifty_fraction()
        roster = sorted(times)
        nan = np.full(n_sims, np.nan)
        rel = RELAYS_DF[(RELAYS_DF["match"] == match) & (RELAYS_DF["gender"] == "Men") & (RELAYS_DF["team"] != "Stanford")]
        # 4x50 Free Relay: opponents' actual times + noise
        self.free_opp = []
        for r in rel[rel["event"] == "4x50 Free Relay"].itertuples(index=False):
            t = pd_num(r.time)
            self.free_opp.append((r.team, nan if t is None else t * nz_opp()))
        day = self.ind.day                        # swimmer-day form, shared with the individual events
        self.free_noise = {s: nz() * day[s] for s in roster}
        # Skins: opponents' entrants per stroke
        self.actual_stroke, _ = actual_skins(match)
        sk = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & CSL_DF["event"].str.startswith("Skins")
                    & (CSL_DF["team"] != "Stanford")]
        opp_teams = sorted(set(rel["team"]))
        slow = np.cumprod([1.0] + ss_mod.SKINS_SLOWDOWN)
        self.skins_opp = {}
        for stroke in STROKES:
            entries = []
            if stroke == self.actual_stroke:
                for (team, swimmer), g in sk.groupby(["team", "swimmer name"]):
                    actual = {int(e[-2]): pd_num(t) for e, t in zip(g["event"], g["time"])}
                    rounds = RelaySkinsScorer._opponent_rounds(actual, "Skins", nz_opp)
                    entries.append((team, [nan if x is None else x for x in rounds]))
            else:
                for team in opp_teams:
                    for _, b in best_two(match, "men", team, stroke):
                        entries.append((team, [b * slow[r] * nz() for r in range(4)]))
            self.skins_opp[stroke] = entries
        self.skins_noise = {(st, s, r): nz() * day[s] for st in STROKES for s in roster for r in range(4)}
        # Super Skins: opponents' actual rounds
        self.ss_opp = []
        for (team, _), g in rel[rel["event"] == "Super Skins"].groupby(["team", "relay"]):
            actual = {int(rd): pd_num(t) for rd, t in zip(g["round"], g["time"])}
            rounds = RelaySkinsScorer._opponent_rounds(actual, "Super Skins", nz_opp)
            self.ss_opp.append((team, [nan if x is None else x for x in rounds]))
        self.ss_noise = {(s, e, r): nz() * day[s] for s in roster for e in MEDLEY for r in range(4)}
        self._free, self._skins, self._ss, self._mean = {}, {}, {}, {}

    # --- 4x50 Free Relay --------------------------------------------------
    def free_relay(self, legs, pens):
        """legs = (A legs, B legs); pens = matching fatigue. Returns (Stanford points per draw,
        {team: P(win)} incl. "Stanford", winner team per draw)."""
        key = (legs, pens)
        if key not in self._free:
            cols = [sum(self.times[s]["50 Free"] * (1 + p) * self.free_noise[s] for s, p in zip(L, P)) - 3 * self.gain
                    for L, P in zip(legs, pens)]
            teams = ["Stanford", "Stanford"] + [t for t, _ in self.free_opp]
            t = np.column_stack(cols + [x for _, x in self.free_opp])
            pts = score_race_batch(teams, t, RELAY_POINTS, JACKPOT["4x50 Free Relay"][0])[:, :2].sum(1)
            winner = np.array(teams, dtype=object)[np.argmin(np.where(np.isnan(t), np.inf, t), axis=1)]
            p_win = {tm: float(np.mean(winner == tm)) for tm in dict.fromkeys(teams)}
            self._free[key] = (pts, p_win, winner)
        return self._free[key]

    # --- Skins ---------------------------------------------------------------
    def skins(self, stroke, pair, start_fatigue):
        """pair = Stanford's 2 entrants; start_fatigue = their fatigue at the Skins start.
        Returns (Stanford points per draw, {swimmer: rounds expected to be swum})."""
        key = (stroke, tuple((s, round(start_fatigue.get(s, 0.0), KEY)) for s in pair))
        if key not in self._skins:
            e50 = event50(stroke)
            teams, cols = [], [[] for _ in range(4)]
            for s in pair:
                f, t_last = start_fatigue.get(s, 0.0), T_SKINS
                for r in range(4):
                    m = round_start("Skins", r + 1)
                    f *= _decay(m - t_last)
                    cols[r].append(self.times[s][e50] * (1 + f) * self.skins_noise[(stroke, s, r)])
                    f, t_last = f + self.per_race * self.fifty, m
                teams.append("Stanford")
            for team, rounds in self.skins_opp[stroke]:
                teams.append(team)
                for r in range(4):
                    cols[r].append(rounds[r])
            rt = [np.column_stack(c) for c in cols]
            pts, alive = eliminate(teams, rt, SKINS_JACKPOT[stroke][0])
            reached = {s: 1 + sum(int(alive[r][:, i].mean() >= 0.5) for r in range(1, 4)) for i, s in enumerate(pair)}
            self._skins[key] = (pts[:, :len(pair)].sum(1), reached)
        return self._skins[key]

    # --- Super Skins -------------------------------------------------------------
    def super_skins(self, legs, pens):
        """legs = (A, B) back/breast/fly/free; pens[R][r][i] = fatigue of leg i of relay R in round r."""
        key = (legs, pens)
        if key not in self._ss:
            teams = ["Stanford", "Stanford"] + [t for t, _ in self.ss_opp]
            rt = []
            for r in range(4):
                cols = [sum(self.times[s][e] * (1 + pens[R][r][i]) * self.ss_noise[(s, e, r)]
                            for i, (s, e) in enumerate(zip(L, MEDLEY))) - 3 * self.gain for R, L in enumerate(legs)]
                rt.append(np.column_stack(cols + [x[r] for _, x in self.ss_opp]))
            pts, _ = eliminate(teams, rt, JACKPOT["Super Skins"][0], table=RELAY_POINTS)
            self._ss[key] = pts[:, :2].sum(1)
        return self._ss[key]

    def individual(self, k, pair, pens):
        return self.ind.points(k, pair, pens)

    def mean(self, kind, *args):
        """Cached expected value of one of the methods above (planning)."""
        key = (kind,) + args
        if key not in self._mean:
            if kind == "ind":
                k, pair, pens = args
                self._mean[key] = float(self.individual(k, pair, dict(pens)).mean())
            elif kind == "ss":
                self._mean[key] = float(self.super_skins(*args).mean())
        return self._mean[key]


def pd_num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


# ---------------------------------------------------------------------------
# Fatigue: before Skins (individual events 0-6 + free relay) and per-swimmer after Skins
# ---------------------------------------------------------------------------
def phase_a(lineup, free, per_race):
    """Fatigue at each pre-Skins swim and every swimmer's fatigue at the Skins start."""
    swims = [(EVENT_START_MIN[("men", IND[k])], s, fm.race_load(IND[k]), ("i", k)) for k in range(FIRST_POST)
             for s in lineup[k]]
    swims += [(FREE_START + j * FREE_LEN / 4, s, fm.fifty_fraction(), ("f", R, j))
              for R, legs in enumerate(free) for j, s in enumerate(legs)]
    swims.sort(key=lambda x: x[0])
    state, ind_pens, free_pens = {}, [dict() for _ in range(FIRST_POST)], [[0.0] * 4, [0.0] * 4]
    for m, s, load, tag in swims:
        f, t = state.get(s, (0.0, m))
        f *= _decay(m - t)
        if tag[0] == "i":
            ind_pens[tag[1]][s] = round(f, KEY)
        else:
            free_pens[tag[1]][tag[2]] = round(f, KEY)
        state[s] = (f + per_race * load, m)
    start = {s: f * _decay(T_SKINS - t) for s, (f, t) in state.items()}
    return ind_pens, (tuple(free_pens[0]), tuple(free_pens[1])), start


_SWIMMER_CACHE: dict = {}


def swimmer_pens(f0, schedule, per_race):
    """Fatigue at each swim of one swimmer after the Skins start. schedule = ((minute, load), ...)."""
    key = (round(f0, KEY), schedule, per_race)
    if key not in _SWIMMER_CACHE:
        f, t, out = f0, T_SKINS, []
        for m, load in schedule:
            f *= _decay(m - t)
            out.append(round(f, KEY))
            f, t = f + per_race * load, m
        _SWIMMER_CACHE[key] = tuple(out)
    return _SWIMMER_CACHE[key]


def post_fatigue(scorer, stroke, pair, post, sup, start):
    """Fatigue of every Stanford swim from Skins to the end. Returns (Skins points per draw,
    {swimmer: Skins rounds expected}, [per later individual event {swimmer: penalty}],
    Super Skins penalties key [relay][round][leg])."""
    per_race, fifty = scorer.per_race, fm.fifty_fraction()
    sk_pts, reached = scorer.skins(stroke, pair, start)
    sched = defaultdict(list)          # swimmer -> [(minute, load, tag)]
    for s, n in reached.items():
        for r in range(n):
            sched[s].append((round_start("Skins", r + 1), fifty, None))
    for j, p in enumerate(post):
        e = IND[FIRST_POST + j]
        for s in p:
            sched[s].append((EVENT_START_MIN[("men", e)], fm.race_load(e), ("i", j)))
    for R, legs in enumerate(sup):
        for i, s in enumerate(legs):
            for r in range(4):
                sched[s].append((round_start("Super Skins", r + 1) + i * SS_LEN / 4, fifty, ("s", R, r, i)))
    ind_pens = [dict() for _ in post]
    ss_pens = [[[0.0] * 4 for _ in range(4)] for _ in range(2)]
    for s, lst in sched.items():
        lst.sort(key=lambda x: x[0])
        pens = swimmer_pens(start.get(s, 0.0), tuple((m, load) for m, load, _ in lst), per_race)
        for (_, _, tag), p in zip(lst, pens):
            if tag is None:
                continue
            if tag[0] == "i":
                ind_pens[tag[1]][s] = p
            else:
                ss_pens[tag[1]][tag[2]][tag[3]] = p
    ss_key = tuple(tuple(tuple(x) for x in R) for R in ss_pens)
    return sk_pts, reached, ind_pens, ss_key


def post_value(scorer, stroke, pair, post, sup, start, arrays=False):
    """Stanford's points from Skins to the end: Skins (entrants `pair`), individual events
    FIRST_POST.. (`post`, one pair each) and Super Skins (`sup`). Expected value, or per-draw
    arrays if arrays=True."""
    sk_pts, _, ind_pens, ss_key = post_fatigue(scorer, stroke, pair, post, sup, start)
    if arrays:
        total = sk_pts.copy()
        for j, p in enumerate(post):
            total += scorer.individual(FIRST_POST + j, p, ind_pens[j])
        return total + scorer.super_skins(sup, ss_key)
    total = float(sk_pts.mean())
    for j, p in enumerate(post):
        total += scorer.mean("ind", FIRST_POST + j, p, tuple(sorted(ind_pens[j].items())))
    return total + scorer.mean("ss", sup, ss_key)


# ---------------------------------------------------------------------------
# Closed-loop response to a stroke: Skins entrants + strategic substitutions
# ---------------------------------------------------------------------------
def sub_moves(times, start, pair, post, sup, ind_counts, relay_counts):
    """Substitutions to consider: a Skins entrant's later individual event or Super Skins leg,
    given to a teammate with room under the limits (the best SUB_TOP by fatigue-adjusted time)."""
    moves = []
    in_ss = set(sup[0]) | set(sup[1])
    for j, p in enumerate(post):
        e = IND[FIRST_POST + j]
        pool = sorted([y for y in times if e in times[y] and y not in p and ind_counts.get(y, 0) < MAX_INDIVIDUAL_EVENTS],
                      key=lambda y: times[y][e] * (1 + start.get(y, 0.0)))[:SUB_TOP]
        for x in p:
            if x in pair:
                moves += [("ind", j, x, y) for y in pool]
    for R, legs in enumerate(sup):
        for i, x in enumerate(legs):
            if x not in pair:
                continue
            e = MEDLEY[i]
            pool = sorted([y for y in times if e in times[y] and y not in in_ss and relay_counts.get(y, 0) < MAX_RELAY_EVENTS],
                          key=lambda y: times[y][e] * (1 + start.get(y, 0.0)))[:SUB_TOP - 1]
            moves += [("ss", R, i, x, y) for y in pool]
    return moves


def apply_move(move, post, sup, ind_counts, relay_counts):
    post, sup = list(post), [list(sup[0]), list(sup[1])]
    ind_counts, relay_counts = dict(ind_counts), dict(relay_counts)
    if move[0] == "ind":
        _, j, x, y = move
        post[j] = tuple(sorted(y if s == x else s for s in post[j]))
        ind_counts[x] -= 1
        ind_counts[y] = ind_counts.get(y, 0) + 1
    else:
        _, R, i, x, y = move
        sup[R][i] = y
        relay_counts[x] -= 1
        relay_counts[y] = relay_counts.get(y, 0) + 1
    return tuple(post), (tuple(sup[0]), tuple(sup[1])), ind_counts, relay_counts


def counts_of(lineup, free, sup):
    ind, rel = defaultdict(int), defaultdict(int)
    for p in lineup:
        for s in p:
            ind[s] += 1
    for legs in list(free) + list(sup):
        for s in legs:
            rel[s] += 1
    return dict(ind), dict(rel)


def best_response(scorer, stroke, plan, start, max_subs=MAX_STRATEGIC_SUBS, fixed_pair=None):
    """(value, entrants, subs, post after subs, Super Skins after subs) for one stroke.
    Entrants: every pair from the SKINS_TOP fastest (fatigue-adjusted 50 in the stroke); the
    2 best pairs then get up to `max_subs` greedy substitutions. fixed_pair = use these
    entrants (no search)."""
    lineup, free, sup = plan
    times, e50 = scorer.times, event50(stroke)
    post = tuple(lineup[FIRST_POST:])
    if fixed_pair is not None:
        pairs = [tuple(fixed_pair)]
    else:
        pool = sorted([s for s in times if e50 in times[s]], key=lambda s: times[s][e50] * (1 + start.get(s, 0.0)))[:SKINS_TOP]
        pairs = list(combinations(pool, 2))
    scored = sorted(((post_value(scorer, stroke, p, post, sup, start), p) for p in pairs), reverse=True)
    ind0, rel0 = counts_of(lineup, free, sup)
    best = None
    for v, pair in scored[:2] if max_subs else scored[:1]:
        cur_post, cur_sup, ic, rc, subs = post, sup, ind0, rel0, []
        for _ in range(max_subs):
            top = None
            for mv in sub_moves(times, start, pair, cur_post, cur_sup, ic, rc):
                np_, ns, nic, nrc = apply_move(mv, cur_post, cur_sup, ic, rc)
                v2 = post_value(scorer, stroke, pair, np_, ns, start)
                if v2 > v + 1e-9 and (top is None or v2 > top[0]):
                    top = (v2, mv, np_, ns, nic, nrc)
            if top is None:
                break
            v, mv, cur_post, cur_sup, ic, rc = top
            subs.append(mv)
        if best is None or v > best[0]:
            best = (v, pair, subs, cur_post, cur_sup)
    return best


def naive_entrants(times, stroke):
    """Coaches' entrants for a stroke they didn't face: their 2 fastest by base 50."""
    e50 = event50(stroke)
    return tuple(sorted(sorted([s for s in times if e50 in times[s]], key=lambda s: times[s][e50])[:2]))


class Planner:
    """Leaf values with the best response, shared caches, and greedy / rollout / MCTS."""

    def __init__(self, match, times, n_sims=200, seed=0, per_race=None, temp=None):
        self.match, self.times = match, times
        self.scorer = FullScorer(match, times, n_sims, seed, per_race=per_race)
        self.p_stroke = ss_mod.stroke_given_team(match, temp)
        self.free_cands, self.ss_cands = free_candidates(times), ss_candidates(times)
        self._leaf, self._resp = {}, {}

    # value of a full plan -------------------------------------------------------
    def responses(self, plan, start):
        lineup, free, sup = plan
        key = (tuple(lineup[FIRST_POST:]), sup, tuple(lineup), free)
        if key not in self._resp:
            self._resp[key] = {s: best_response(self.scorer, s, plan, start) for s in STROKES}
        return self._resp[key]

    def leaf_value(self, plan):
        lineup, free, sup = plan
        key = (tuple(tuple(sorted(p)) for p in lineup), free, sup)
        if key not in self._leaf:
            ind_pens, free_pens, start = phase_a(lineup, free, self.scorer.per_race)
            pre = sum(self.scorer.mean("ind", k, lineup[k], tuple(sorted(ind_pens[k].items()))) for k in range(FIRST_POST))
            pts, p_win, _ = self.scorer.free_relay(free, free_pens)
            v = {s: r[0] for s, r in self.responses(plan, start).items()}
            exp_v = sum(p * sum(self.p_stroke[t][s] * v[s] for s in STROKES) for t, p in p_win.items() if t != "Stanford")
            exp_v += p_win.get("Stanford", 0.0) * max(v.values())
            self._leaf[key] = pre + float(pts.mean()) + exp_v
        return self._leaf[key]

    # completion and actions ---------------------------------------------------------
    def complete(self, prefix):
        """Fill the remaining slots: greedy individual events, default relays."""
        lineup, free, sup, counts = [], None, None, {}
        for slot, a in zip(SLOTS, prefix):
            if slot == "free":
                free = a
            elif slot == "super":
                sup = a
            else:
                lineup.append(tuple(sorted(a)))
                for s in a:
                    counts[s] = counts.get(s, 0) + 1
        lineup += [tuple(sorted(p)) for p in greedy_lineup(self.times, start=len(lineup), counts=counts)]
        return (tuple(lineup), free or self.free_cands[0], sup or self.ss_cands[0])

    def actions(self, slot, prefix, top=None):
        if slot == "free":
            return list(self.free_cands)
        if slot == "super":
            return list(self.ss_cands)
        counts = {}
        for sl, a in zip(SLOTS, prefix):
            if sl not in ("free", "super"):
                for s in a:
                    counts[s] = counts.get(s, 0) + 1
        e = IND[slot]
        el = [s for s in self.times if e in self.times[s] and counts.get(s, 0) < MAX_INDIVIDUAL_EVENTS]
        if top:
            el = sorted(el, key=lambda s: self.times[s][e])[:top]
            pairs = sorted(combinations(el, 2), key=lambda p: sum(self.times[s][e] for s in p))
        else:
            pairs = list(combinations(sorted(el), 2))
        return pairs or [tuple(el)]

    # policies -------------------------------------------------------------------------
    def greedy(self):
        return self.complete(())

    def rollout(self):
        prefix = ()
        for slot in SLOTS:
            best = max(self.actions(slot, prefix), key=lambda a: self.leaf_value(self.complete(prefix + (a,))))
            prefix += (best,)
        return self.complete(prefix)

    def mcts(self, iterations=1000):
        prefix = ()
        for d in range(len(SLOTS)):
            prefix += (self._search(prefix, iterations),)
        return self.complete(prefix)

    def _search(self, prefix, iterations):
        """MCTS (UCB1, max backup, values rescaled to [0, 1]) from decision len(prefix)."""
        def node(pfx):
            d = len(pfx)
            return {"pfx": pfx, "untried": self.actions(SLOTS[d], pfx, MCTS_TOP) if d < len(SLOTS) else [],
                    "children": {}, "n": 0, "best": -math.inf}
        root = node(prefix)
        lo, hi = math.inf, -math.inf
        for _ in range(iterations):
            nd, path = root, [root]
            while len(nd["pfx"]) < len(SLOTS) and not nd["untried"] and nd["children"]:
                log_n, span = math.log(nd["n"]), (hi - lo if hi > lo else 1.0)
                nd = max(nd["children"].values(),
                         key=lambda c: (c["best"] - lo) / span + UCB_C * math.sqrt(log_n / c["n"]))
                path.append(nd)
            if len(nd["pfx"]) < len(SLOTS) and nd["untried"]:
                a = nd["untried"].pop(0)
                child = node(nd["pfx"] + (a,))
                nd["children"][a] = child
                nd = child
                path.append(nd)
            value = self.leaf_value(self.complete(nd["pfx"]))
            lo, hi = min(lo, value), max(hi, value)
            for x in path:
                x["n"] += 1
                x["best"] = max(x["best"], value)
        return max(root["children"].items(), key=lambda kv: kv[1]["n"])[0]


# ---------------------------------------------------------------------------
# Evaluation on fresh draws
# ---------------------------------------------------------------------------
def evaluate(plan, response, planner, ev, p_stroke):
    """Stanford's total per fresh draw: (a) on the actual stroke, (b) over the stroke model.

    response: "best" (best response chosen on the PLANNING draws) or "coaches" (actual
    entrants for the actual stroke, naive best-2 for the others; no subs). Stanford, if it
    wins the relay, picks the stroke with the highest planning value of its response.
    Returns (total_a, total_b, {stroke: (entrants, subs)})."""
    lineup, free, sup = plan
    ind_pens, free_pens, start = phase_a(lineup, free, ev.per_race)
    pre = sum(ev.individual(k, lineup[k], ind_pens[k]) for k in range(FIRST_POST))
    free_pts, _, winner = ev.free_relay(free, free_pens)
    pre = pre + free_pts
    actual_stroke, actual_pair = actual_skins(planner.match)
    resp, plan_v, post_arr = {}, {}, {}
    for s in STROKES:
        if response == "best":
            v, pair, subs, post, sup2 = best_response(planner.scorer, s, plan, start)
        else:
            pair = actual_pair if s == actual_stroke else naive_entrants(planner.times, s)
            v, pair, subs, post, sup2 = best_response(planner.scorer, s, plan, start, max_subs=0, fixed_pair=pair)
        resp[s], plan_v[s] = (pair, subs), v
        post_arr[s] = post_value(ev, s, pair, post, sup2, start, arrays=True)
    total_a = pre + post_arr[actual_stroke]
    choice = max(STROKES, key=lambda s: plan_v[s])
    w = np.zeros((ev.n, len(STROKES)))
    for team, probs in p_stroke.items():
        mask = winner == team
        w[mask] = [probs[s] for s in STROKES]
    w[winner == "Stanford"] = [float(s == choice) for s in STROKES]
    total_b = pre + sum(w[:, i] * post_arr[s] for i, s in enumerate(STROKES))
    return total_a, total_b, resp


def fmt_plan(plan):
    lineup, free, sup = plan
    last = lambda s: s.split()[-1]  # noqa: E731
    return {"individual": {e: " & ".join(map(last, p)) for e, p in zip(IND, lineup)},
            "4x50 Free Relay": [" - ".join(map(last, L)) for L in free],
            "Super Skins": [" - ".join(map(last, L)) for L in sup]}
