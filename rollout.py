"""Rollout policy for the men's individual-event lineup.

MDP (see CLAUDE.md):
  state  = current event + how many races each swimmer has swum and when (which sets
           their remaining events and their fatigue); both follow from the lineup so far
  action = the pair of swimmers entered in the current event
Rollout estimates, for each legal pair a at event k,
  Q(s, a) = E[Stanford points at event k + points in events k+1.. with greedy finishing the lineup]
by simulation, and picks the pair with the highest Q. Events before k are already fixed
and don't depend on a, so they are left out of Q.

Every action at every event is scored on the same random draws (common random
numbers), so differences in Q come from the swimmers, not from luck. The chosen lineup
is then evaluated on fresh draws with first_model.simulate_meet.
"""
import time
from itertools import combinations

import numpy as np

from csl_rules import INDIVIDUAL_POINTS, jackpot_threshold, score_race_batch
from first_model import (
    CSL_DF, FATIGUE_PER_RACE, MATCHES, MEN_INDIVIDUAL_EVENT_OBJS, MEN_INDIVIDUAL_EVENTS, actual_lineup, base_times,
    eligible_swimmers, fatigue_penalties, greedy_lineup, opponent_entries,
)


class EventScorer:
    """Stanford's points in one event, for a fixed set of `n_sims` random draws.

    The draws are made once: a noise factor per (event, Stanford swimmer) and per
    opponent entry. Results are cached by (event, swimmers, fatigue penalties), so a pair
    that shows up in many rollouts is only simulated once.
    """

    def __init__(self, match: str, times: dict[str, dict[str, float]],
                 n_sims: int = 200, noise: float = 0.01, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.times, self.n_sims = times, n_sims
        opponents = opponent_entries(match)
        self.opponents = []  # per event: [(team, swimmer, times over sims or None)]
        for event in MEN_INDIVIDUAL_EVENTS:
            self.opponents.append([
                (team, s, None if t is None else t * (1 + rng.normal(0, noise, n_sims)))
                for team, s, t in opponents.get(event, [])
            ])
        self.noise = {
            (k, s): 1 + rng.normal(0, noise, n_sims)
            for k in range(len(MEN_INDIVIDUAL_EVENTS)) for s in sorted(times)
        }
        self.cache: dict[tuple, np.ndarray] = {}

    def points(self, k: int, pair: tuple[str, ...], penalties: dict[str, float]) -> np.ndarray:
        """Stanford's points in event k over the n_sims draws (array of length n_sims)."""
        key = (k,) + tuple(sorted((s, round(penalties.get(s, 0.0), 6)) for s in pair))
        if key in self.cache:
            return self.cache[key]
        event = MEN_INDIVIDUAL_EVENT_OBJS[k]
        stanford = []
        for s in pair:
            base = self.times[s].get(event.name)
            stanford.append((s, None if base is None else base * (1 + penalties.get(s, 0.0)) * self.noise[(k, s)]))
        # All n_sims races at once: one column per entry, NaN = DNS
        entries = stanford + [(team, t) for team, _, t in self.opponents[k]]
        teams = ["Stanford"] * len(stanford) + [team for team, _, _ in self.opponents[k]]
        times = np.column_stack([np.full(self.n_sims, np.nan) if t is None else t for _, t in entries])
        pts = score_race_batch(teams, times, INDIVIDUAL_POINTS, jackpot_threshold(event))
        out = pts[:, : len(stanford)].sum(1)
        self.cache[key] = out
        return out


def rollout_lineup(
    match: str, times: dict[str, dict[str, float]], n_sims: int = 200, noise: float = 0.01,
    seed: int = 0, verbose: bool = False, per_race: float = FATIGUE_PER_RACE,
) -> list[tuple[str, ...]]:
    """Rollout policy: at each event, enter the legal pair with the highest estimated Q.

    per_race: fatigue added per race (see first_model.fatigue_penalties); 0 = no fatigue.
    """
    scorer = EventScorer(match, times, n_sims, noise, seed)
    n_events = len(MEN_INDIVIDUAL_EVENTS)
    lineup: list[tuple[str, ...]] = []
    counts: dict[str, int] = {}
    for k, event in enumerate(MEN_INDIVIDUAL_EVENTS):
        eligible = sorted(eligible_swimmers(times, event, counts))
        actions = list(combinations(eligible, 2)) or [tuple(eligible)]
        q_values = []
        for action in actions:
            after = dict(counts)
            for s in action:
                after[s] = after.get(s, 0) + 1
            full = lineup + [action] + greedy_lineup(times, start=k + 1, counts=after)
            penalties = fatigue_penalties(full, per_race=per_race)
            q = sum(scorer.points(j, full[j], penalties[j]).mean() for j in range(k, n_events))
            q_values.append((q, action))
        q_values.sort(key=lambda qa: -qa[0])
        best = q_values[0][1]
        if verbose:
            top = ", ".join(f"{' & '.join(a)} {q:.1f}" for q, a in q_values[:3])
            print(f"  {event:<11} {len(actions):>3} pairs | top Q: {top}")
        lineup.append(best)
        for s in best:
            counts[s] = counts.get(s, 0) + 1
    return lineup


def evaluate(
    lineups: dict[str, list[tuple[str, ...]]], match: str, times: dict[str, dict[str, float]],
    n_sims: int = 5000, seed: int = 12345, per_race: float = FATIGUE_PER_RACE,
    scorer: "EventScorer | None" = None,
) -> dict[str, np.ndarray]:
    """{name: Stanford's total points in each of n_sims simulated meets}.

    All lineups are scored on the same fresh draws (common random numbers), with a seed
    different from the one rollout optimised on, so per-meet differences between lineups
    come from the lineups, not from luck. Pass `scorer` to reuse its draws and cache.
    """
    scorer = scorer or EventScorer(match, times, n_sims, seed=seed)
    out = {}
    for name, lineup in lineups.items():
        penalties = fatigue_penalties(lineup, per_race=per_race)
        out[name] = sum(scorer.points(k, lineup[k], penalties[k]) for k in range(len(lineup)))
    return out


if __name__ == "__main__":
    rows = []
    for match in MATCHES:
        times = base_times(match)
        start = time.time()
        print(f"\n=== {match} ===")
        rollout = rollout_lineup(match, times, verbose=True)
        greedy = greedy_lineup(times)
        actual = actual_lineup(match)
        print(f"rollout took {time.time() - start:.0f} s")
        print(f"{'event':<11} {'rollout':<45} {'greedy':<45} actual")
        for event, r, g, a in zip(MEN_INDIVIDUAL_EVENTS, rollout, greedy, actual):
            print(f"{event:<11} {', '.join(r):<45} {', '.join(g):<45} {', '.join(a)}")
        real = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & (CSL_DF["team"] == "Stanford")
                      & CSL_DF["event"].isin(MEN_INDIVIDUAL_EVENTS)]["points"].sum()
        pts = evaluate({"actual": actual, "greedy": greedy, "rollout": rollout}, match, times)
        diff = pts["rollout"] - pts["greedy"]
        rows.append((match, real, pts["actual"].mean(), pts["greedy"].mean(), pts["rollout"].mean(),
                     diff.mean(), diff.std() / np.sqrt(len(diff))))

    print("\nEvaluated on 5,000 fresh simulated meets (same draws for every lineup)")
    print(f"{'meet':<14} {'real':>6} {'actual':>8} {'greedy':>8} {'rollout':>8} {'rollout - greedy':>20}")
    for match, real, a, g, r, d, se in rows:
        print(f"{match:<14} {real:6.1f} {a:8.1f} {g:8.1f} {r:8.1f} {d:+12.1f} (SE {se:.1f})")
