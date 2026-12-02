"""Monte Carlo tree search (MCTS) policy for the men's individual-event lineup.

Same MDP as rollout.py: state = current event + each swimmer's races so far (remaining
events and fatigue); action = the pair entered in the current event.

At each event, MCTS runs `iterations` simulations from that event, then picks the
most-visited action at the root, locks it in, and re-plans from scratch at the next event.
Each iteration:
  1. Selection: from the root, repeatedly pick the child with the highest UCB1 score
         V(child) + c * sqrt(ln N(parent) / N(child)),
     with V rescaled to [0, 1] by the lowest and highest values seen so far in this
     search, and c = sqrt(2). Unvisited actions are tried first.
     V = the best value found below the child (backup="max", default) or the average
     (backup="mean", standard UCT). Leaf values are deterministic expected points, so an
     action is as good as its best continuation; averaging drags a good action down with
     every poor continuation explored below it. With "mean", MCTS fell short of rollout
     at the Wild Card even with 10,000 iterations (planning value 125.7 vs 127.7); with
     "max" it matches rollout at every meet from 100-1,000 iterations.
  2. Expansion: add one untried action (pair) as a new child.
  3. Rollout: finish the lineup with greedy and value it as the expected Stanford points
     from the root event to the end of the meet, using the fatigue-aware expected-points
     table (rollout.EventScorer: 200 draws, cached by event, pair and fatigue penalties).
  4. Backpropagation: add the value to every node on the path.
Actions are limited to pairs from the 6 fastest eligible swimmers (by base time): 15 pairs.

Because the table holds expected points, a leaf's value is deterministic, so greedy
completions and lineup values are cached.
"""
import math
import time
from itertools import combinations

from first_model import (
    CSL_DF, FATIGUE_PER_RACE, MATCHES, MEN_INDIVIDUAL_EVENTS, actual_lineup, base_times,
    eligible_swimmers, fatigue_greedy_lineup, fatigue_penalties, fixed_swims, greedy_lineup,
)
from rollout import EventScorer, evaluate, rollout_lineup

N_EVENTS = len(MEN_INDIVIDUAL_EVENTS)
UCB_C = math.sqrt(2)
TOP_SWIMMERS = 6
BACKUP = "max"    # node value in UCB1: "max" (best value found below it, default) or "mean" (standard)


class _Node:
    __slots__ = ("event", "prefix", "counts", "untried", "children", "visits", "total", "best")

    def __init__(self, event, prefix, counts, untried):
        self.event, self.prefix, self.counts, self.untried = event, prefix, counts, untried
        self.children: dict = {}
        self.visits, self.total, self.best = 0, 0.0, -math.inf


class MCTSPlanner:
    """Holds the expected-points table and the caches shared by every search for one meet."""

    def __init__(self, match, times, n_sims=200, seed=0, per_race=FATIGUE_PER_RACE, top=TOP_SWIMMERS,
                 c=UCB_C, backup=BACKUP):
        self.times, self.per_race, self.top, self.c, self.backup = times, per_race, top, c, backup
        self.scorer = EventScorer(match, times, n_sims, seed=seed)
        self.fixed = fixed_swims(match)  # actual relay legs / Skins rounds: fixed fatigue sources
        self._expected: dict = {}
        self._greedy: dict = {}
        self._values: dict = {}
        self._extra: dict = {}

    def actions(self, event_idx, counts):
        """Pairs from the `top` fastest eligible swimmers, fastest pairs first."""
        event = MEN_INDIVIDUAL_EVENTS[event_idx]
        swimmers = sorted(eligible_swimmers(self.times, event, counts), key=lambda s: self.times[s][event])[: self.top]
        pairs = list(combinations(swimmers, 2)) or [tuple(swimmers)]
        return sorted(pairs, key=lambda p: sum(self.times[s][event] for s in p))

    def _completion(self, start, counts):
        key = (start, tuple(sorted(counts.items())))
        if key not in self._greedy:
            self._greedy[key] = tuple(greedy_lineup(self.times, start=start, counts=counts))
        return self._greedy[key]

    def event_values(self, lineup):
        """Expected Stanford points in each event of a full lineup (with fatigue)."""
        key = tuple(tuple(sorted(p)) for p in lineup)
        if key not in self._values:
            penalties = fatigue_penalties(list(lineup), per_race=self.per_race, fixed=self.fixed)
            vals = []
            for k, (pair, pen) in enumerate(zip(lineup, penalties)):
                pkey = (k,) + tuple(sorted((s, round(pen.get(s, 0.0), 6)) for s in pair))
                if pkey not in self._expected:
                    self._expected[pkey] = float(self.scorer.points(k, pair, pen).mean())
                vals.append(self._expected[pkey])
            self._values[key] = vals
        return self._values[key]

    def extra_value(self, lineup):
        """Expected relay + Skins + Super Skins points of a full lineup (cached)."""
        key = tuple(tuple(sorted(p)) for p in lineup)
        if key not in self._extra:
            self._extra[key] = float(self.scorer.extra(list(lineup), self.per_race).mean())
        return self._extra[key]

    def search(self, root_event, prefix, counts, iterations):
        """Run MCTS from `root_event`; returns (most-visited action, root node)."""
        root = _Node(root_event, prefix, counts, self.actions(root_event, counts))
        lo, hi = math.inf, -math.inf
        for _ in range(iterations):
            node, path = root, [root]
            # 1. Selection
            while node.event < N_EVENTS and not node.untried and node.children:
                log_n = math.log(node.visits)
                span = hi - lo if hi > lo else 1.0

                def ucb(child):
                    v = child.best if self.backup == "max" else child.total / child.visits
                    q = (v - lo) / span
                    return q + self.c * math.sqrt(log_n / child.visits)

                node = max(node.children.values(), key=ucb)
                path.append(node)
            # 2. Expansion
            if node.event < N_EVENTS and node.untried:
                action = node.untried.pop(0)
                counts = dict(node.counts)
                for s in action:
                    counts[s] = counts.get(s, 0) + 1
                nxt = node.event + 1
                child = _Node(nxt, node.prefix + (action,), counts,
                              self.actions(nxt, counts) if nxt < N_EVENTS else [])
                node.children[action] = child
                node = child
                path.append(node)
            # 3. Rollout: greedy completion, valued from the root event on
            full = node.prefix + self._completion(node.event, node.counts) if node.event < N_EVENTS else node.prefix
            value = sum(self.event_values(full)[root_event:]) + self.extra_value(full)
            lo, hi = min(lo, value), max(hi, value)
            # 4. Backpropagation
            for n in path:
                n.visits += 1
                n.total += value
                n.best = max(n.best, value)
        best = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
        return best, root

    def lineup(self, iterations, verbose=False):
        """Plan event by event: search, lock in the most-visited pair, re-plan at the next event."""
        prefix, counts = (), {}
        for k, event in enumerate(MEN_INDIVIDUAL_EVENTS):
            best, root = self.search(k, prefix, counts, iterations)
            if verbose:
                top = sorted(root.children.items(), key=lambda kv: -kv[1].visits)[:3]
                print(f"  {event:<11} " + ", ".join(
                    f"{' & '.join(a)} (n={c.visits}, Q={c.total / c.visits:.1f})" for a, c in top))
            prefix = prefix + (best,)
            for s in best:
                counts[s] = counts.get(s, 0) + 1
        return list(prefix)


def mcts_lineup(match, times, iterations=1000, per_race=FATIGUE_PER_RACE, n_sims=200, seed=0, c=UCB_C,
                backup=BACKUP, verbose=False):
    """MCTS policy (see module docstring). Returns one pair per men's individual event."""
    return MCTSPlanner(match, times, n_sims, seed, per_race, c=c, backup=backup).lineup(iterations, verbose)


if __name__ == "__main__":
    ITERATIONS = [100, 1000, 10000]
    rows = []
    names = ["actual", "greedy", "fatigue_greedy", "rollout"] + [f"mcts_{it}" for it in ITERATIONS] + ["mcts_mean_10000"]
    for match in MATCHES:
        times = base_times(match)
        print(f"\n=== {match} ===")
        lineups = {"actual": actual_lineup(match), "greedy": greedy_lineup(times),
                   "fatigue_greedy": fatigue_greedy_lineup(times, fixed=fixed_swims(match))}
        start = time.time()
        lineups["rollout"] = rollout_lineup(match, times)
        timing = {"rollout": time.time() - start}
        for it in ITERATIONS:
            start = time.time()
            lineups[f"mcts_{it}"] = mcts_lineup(match, times, iterations=it)
            timing[f"mcts_{it}"] = time.time() - start
        start = time.time()
        lineups["mcts_mean_10000"] = mcts_lineup(match, times, iterations=10000, backup="mean")
        timing["mcts_mean_10000"] = time.time() - start
        pts = evaluate(lineups, match, times)
        greedy = lineups["greedy"]
        print(f"{'lineup':<16} {'points':>8} {'vs greedy':>10} {'time (s)':>9}  events differing from greedy")
        for name, lineup in lineups.items():
            diff = [f"{e}: {' & '.join(p)}" for e, p, g in zip(MEN_INDIVIDUAL_EVENTS, lineup, greedy) if set(p) != set(g)]
            gain = (pts[name] - pts["greedy"]).mean()
            t = f"{timing[name]:9.1f}" if name in timing else " " * 9
            print(f"{name:<16} {pts[name].mean():8.1f} {gain:+10.1f} {t}  {'; '.join(diff) or '-'}")
        real = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & (CSL_DF["team"] == "Stanford")
                      & CSL_DF["event"].isin(MEN_INDIVIDUAL_EVENTS)]["points"].sum()
        rows.append((match, real, {k: v.mean() for k, v in pts.items()}))

    print("\nEvaluated on 5,000 fresh simulated meets (same draws for every lineup), fatigue 3% per race")
    print(f"{'meet':<14} {'real':>6} " + " ".join(f"{n:>15}" for n in names))
    for match, real, p in rows:
        print(f"{match:<14} {real:6.1f} " + " ".join(f"{p[n]:15.1f}" for n in names))
