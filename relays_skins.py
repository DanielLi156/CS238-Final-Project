"""Points from the men's 4x50 Free Relay, Skins and Super Skins, with Stanford's ACTUAL
entrants (no decisions yet) but lineup-dependent fatigue.

Stanford's relay legs and Skins rounds are swum by swimmers who are tired (or not) from
their individual events, so the individual-event lineup changes these points too.

Stanford times (per simulated meet):
  - a 50 in stroke X = the swimmer's base time in "50 X" (first_model.base_times; 50 Back /
    Breast / Fly filled by cross-event prediction from the 100 if missing)
    * (1 + fatigue at that moment, first_model.fatigue_at) * (1 + 1% noise)
  - relay = sum of its 4 legs - the exchange gain for each of legs 2-4 (moving start;
    fit_exchange_gain).
    4x50 Free: four 50 Free legs. Super Skins: 50 Back, 50 Breast, 50 Fly, 50 Free.
Opponents: their actual time in that race/round + the same noise. In a Skins / Super Skins
round they didn't actually reach, their last actual round time times the typical
round-to-round slowdown (SKINS_ROUND_SLOWDOWN). Actual DSQs stay DSQs.
Skins / Super Skins: 4 elimination rounds simulated in order; the fastest advance
(csl_rules.ELIMINATION_ROUNDS: 8 -> 6 -> 4 -> 2 -> 1). Round r pays the first `paid`
places of INDIVIDUAL_POINTS (Skins) or RELAY_POINTS (Super Skins); this reproduces 62 of
64 real Skins rounds. Skins stroke and entrants are the actual ones (chosen live).
Simplifications: Stanford's actual relay legs, Skins rounds and Super Skins rounds are the
fixed fatigue sources (first_model.fixed_swims) even in a simulated meet where a Stanford
swimmer is knocked out earlier or goes further; Stanford's actual relay DSQs are swum.
"""
import numpy as np

from csl_rules import (
    ELIMINATION_ROUNDS, INDIVIDUAL_POINTS, JACKPOT, RELAY_POINTS, SKINS_JACKPOT, score_race_batch,
)
import first_model as fm
from first_model import (
    CSL_DF, EVENT_START_MIN, FATIGUE_PER_RACE, MATCHES, RACE_MIN, RELAYS_DF, actual_lineup, base_times,
    fatigue_at, fixed_swims, round_start,
)

# Exchange gain per relay leg 2-4 (moving start), fitted by fit_exchange_gain() at the
# current fatigue settings; typical values are 0.5-0.8 s.
# Median round-to-round time ratio (same swimmer / relay) over all 8 CSL meets, both genders
SKINS_ROUND_SLOWDOWN = {"Skins": [1.0163, 1.0050, 1.0106], "Super Skins": [1.0096, 1.0030, 1.0055]}
MEDLEY = ["50 Back", "50 Breast", "50 Fly", "50 Free"]
OUT = 1e6  # time given to entrants knocked out of a round: they finish last and score 0
# Results are reused for fatigue that agrees to 4 decimals (0.01% of a time, ~0.005 s on a
# 50), far below the 1% noise; without this, Skins / Super Skins are re-simulated for
# almost every lineup because distant races change fatigue by tiny amounts.
KEY_DECIMALS = 4


_GAIN_CACHE: dict = {}


def fit_exchange_gain(per_race: float = FATIGUE_PER_RACE) -> float:
    """Relay exchange gain (s per leg 2-4) = median over Stanford's completed round-1 relays
    (4x50 Free and Super Skins, all three meets) of
        (sum of the legs' predicted flat-start 50s, with fatigue from the actual lineup
         and fixed swims - actual relay time) / 3.
    Uses the meets being evaluated (a single constant shared by every lineup)."""
    key = (per_race, fm.fifty_fraction(), fm.FATIGUE_DISTANCE_EXP)
    if key not in _GAIN_CACHE:
        gains = []
        for match in MATCHES:
            times, lineup = base_times(match), actual_lineup(match)
            rel = RELAYS_DF[(RELAYS_DF["match"] == match) & (RELAYS_DF["gender"] == "Men")
                            & (RELAYS_DF["team"] == "Stanford") & (RELAYS_DF["round"] == 1)]
            for r in rel.itertuples(index=False):
                actual = _num(r.time)
                if actual is None:
                    continue
                legs = [r[7], r[8], r[9], r[10]]
                events = ["50 Free"] * 4 if r.event == "4x50 Free Relay" else MEDLEY
                start = EVENT_START_MIN[("men", r.event)]
                length = RACE_MIN[("men", r.event)]
                pen = fatigue_at(lineup, [(start + k * length / 4, s) for k, s in enumerate(legs)],
                                 per_race=per_race, fixed=fixed_swims(match))
                pred = sum(times[s][e] * (1 + p) for s, e, p in zip(legs, events, pen))
                gains.append((pred - actual) / 3)
        _GAIN_CACHE[key] = float(np.median(gains))
    return _GAIN_CACHE[key]


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


class RelaySkinsScorer:
    """Stanford's points in the men's 4x50 Free Relay, Skins and Super Skins of one meet,
    over a fixed set of n_sims draws, cached by the fatigue of the Stanford swims."""

    def __init__(self, match: str, times: dict, n_sims: int = 200, noise: float | None = None, seed: int = 7,
                 day: dict | None = None):
        self.match, self.times, self.n_sims = match, times, n_sims
        self._gain: dict = {}
        rng = np.random.default_rng(seed)
        noise = fm.STANFORD_NOISE if noise is None else noise
        draw = lambda: 1 + rng.normal(0, noise, n_sims)  # noqa: E731   (Stanford, predicted)
        draw_opp = lambda: 1 + rng.normal(0, fm.OPPONENT_NOISE, n_sims)  # noqa: E731   (opponents, actual)
        dayf = lambda s: 1.0 if day is None else day[s]  # noqa: E731   swimmer-day form (shared with EventScorer)
        self.queries: list[tuple[float, str]] = []  # (minute, swimmer) whose fatigue we need

        self.event_queries = {"4x50 Free Relay": [], "Skins": [], "Super Skins": []}
        current = []

        def query(minute, swimmer):
            self.queries.append((minute, swimmer))
            current.append(len(self.queries) - 1)
            return len(self.queries) - 1

        # 4x50 Free Relay: one final, 8 relays
        rel = RELAYS_DF[(RELAYS_DF["match"] == match) & (RELAYS_DF["gender"] == "Men")]
        free = rel[rel["event"] == "4x50 Free Relay"]
        start, length = EVENT_START_MIN[("men", "4x50 Free Relay")], RACE_MIN[("men", "4x50 Free Relay")]
        self.free = []  # (team, legs [(base, query, noise)] or None, actual time * noise or None)
        for r in free.itertuples(index=False):
            if r.team == "Stanford":
                legs = [(times[s]["50 Free"], query(start + k * length / 4, s), draw() * dayf(s))
                        for k, s in enumerate([r[7], r[8], r[9], r[10]])]
                self.free.append((r.team, legs, None))
            else:
                t = _num(r.time)
                self.free.append((r.team, None, None if t is None else t * draw_opp()))

        self.event_queries["4x50 Free Relay"], current = current, []
        # Skins: entrants = actual round-1 swimmers; their time in every round
        sk = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & CSL_DF["event"].str.startswith("Skins")]
        self.skins_stroke = sk["event"].iloc[0].split()[2].lower()  # "Skins 50 Breast (R1)" -> "breast"
        event50 = f"50 {self.skins_stroke.capitalize()}"
        self.skins = []  # (team, [per-round times or (base, query, noise)])
        for (team, swimmer), g in sk.groupby(["team", sk.columns[0]]):
            actual = {int(e[-2]): _num(t) for e, t in zip(g["event"], g["time"])}
            if team == "Stanford":
                rounds = [(times[swimmer][event50], query(round_start("Skins", r), swimmer), draw() * dayf(swimmer)) for r in range(1, 5)]
            else:
                rounds = self._opponent_rounds(actual, "Skins", draw_opp)
            self.skins.append((team, rounds))

        self.event_queries["Skins"], current = current, []
        # Super Skins: 8 relays; Stanford relays from their round-1 legs
        ss = rel[rel["event"] == "Super Skins"]
        self.super = []
        length = RACE_MIN[("men", "Super Skins")]
        for (team, letter), g in ss.groupby(["team", "relay"]):
            if team == "Stanford":
                r1 = g[g["round"] == 1].iloc[0]
                legs = [r1["leg 1"], r1["leg 2"], r1["leg 3"], r1["leg 4"]]
                rounds = [[(times[s][ev], query(round_start("Super Skins", r) + k * length / 4, s), draw() * dayf(s))
                           for k, (s, ev) in enumerate(zip(legs, MEDLEY))] for r in range(1, 5)]
            else:
                actual = {int(rd): _num(t) for rd, t in zip(g["round"], g["time"])}
                rounds = self._opponent_rounds(actual, "Super Skins", draw_opp)
            self.super.append((team, rounds))
        self.event_queries["Super Skins"] = current
        self.cache: dict = {}  # per event, keyed by the fatigue of that event's Stanford swims

    @staticmethod
    def _opponent_rounds(actual: dict, event: str, draw) -> list:
        """Opponent's time in rounds 1-4: actual if swum, else last actual * typical slowdown."""
        out, last = [], None
        for r in range(1, 5):
            if r in actual:
                last = actual[r]
                out.append(None if last is None else last * draw())
            else:
                last = None if last is None else last * SKINS_ROUND_SLOWDOWN[event][r - 2]
                out.append(None if last is None else last * draw())
        return out

    def _relay_time(self, legs, pen):
        t = sum(base * (1 + pen[q]) * nz for base, q, nz in legs)
        return t - 3 * self.gain

    def _elimination(self, entries, pen, table, threshold, relay):
        """Simulate 4 rounds; returns Stanford's points over the draws."""
        teams = [team for team, _ in entries]
        alive = np.ones((self.n_sims, len(entries)), dtype=bool)
        total = np.zeros(self.n_sims)
        for r, (paid, advance) in enumerate(ELIMINATION_ROUNDS):
            cols = []
            for team, rounds in entries:
                x = rounds[r]
                if team == "Stanford":
                    col = self._relay_time(x, pen) if relay else x[0] * (1 + pen[x[1]]) * x[2]
                else:
                    col = np.full(self.n_sims, np.nan) if x is None else x
                cols.append(col)
            t = np.where(alive, np.column_stack(cols), OUT)
            pts = score_race_batch(teams, t, table[:paid], threshold)
            total += pts[:, [i for i, tm in enumerate(teams) if tm == "Stanford"]].sum(1)
            order = np.argsort(np.where(np.isnan(t), np.inf, t), axis=1, kind="stable")
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(len(entries))[None, :].repeat(self.n_sims, 0), axis=1)
            alive = alive & (rank < advance)
        return total

    def points(self, lineup, per_race: float = FATIGUE_PER_RACE) -> dict[str, np.ndarray]:
        """{"4x50 Free Relay", "Skins", "Super Skins": Stanford's points over the draws}.

        Each event is cached separately, keyed only by the fatigue of its own Stanford
        swims (rounded to KEY_DECIMALS), so lineups that differ elsewhere reuse it (e.g. the
        relay only depends on the first three individual events)."""
        pen = fatigue_at(lineup, self.queries, per_race=per_race, fixed=fixed_swims(self.match))
        self.gain = fit_exchange_gain(per_race)
        out = {}
        for event, compute in (("4x50 Free Relay", self._free_relay), ("Skins", self._skins),
                               ("Super Skins", self._super_skins)):
            key = (event, per_race, fm.fifty_fraction()) + tuple(round(pen[q], KEY_DECIMALS) for q in self.event_queries[event])
            if key not in self.cache:
                self.cache[key] = compute(pen)
            out[event] = self.cache[key]
        return out

    def _free_relay(self, pen):
        teams = [team for team, _, _ in self.free]
        cols = [self._relay_time(legs, pen) if legs else (np.full(self.n_sims, np.nan) if t is None else t)
                for _, legs, t in self.free]
        pts = score_race_batch(teams, np.column_stack(cols), RELAY_POINTS, JACKPOT["4x50 Free Relay"][0])
        return pts[:, [i for i, tm in enumerate(teams) if tm == "Stanford"]].sum(1)

    def _skins(self, pen):
        return self._elimination(self.skins, pen, INDIVIDUAL_POINTS, SKINS_JACKPOT[self.skins_stroke][0], relay=False)

    def _super_skins(self, pen):
        return self._elimination(self.super, pen, RELAY_POINTS, JACKPOT["Super Skins"][0], relay=True)

    def total(self, lineup, per_race: float = FATIGUE_PER_RACE) -> np.ndarray:
        return sum(self.points(lineup, per_race).values())
