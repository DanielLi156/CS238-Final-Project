import numpy as np
import pandas as pd

from csl_rules import (
    EVENTS, INDIVIDUAL_POINTS, MAX_INDIVIDUAL_EVENTS, Gender, Kind,
    jackpot_threshold, score_race_batch,
)
from load_data import build_times, load_csl, load_current_swims, load_meet_labels, meet_key

# Every swim by the current Stanford men's roster (all courses, all meets)
SWIMS = load_current_swims()
SWIMS["label"] = SWIMS["meet"].str.strip().map(load_meet_labels())

# CSL results for the meets Stanford swam in (csl_match_3, csl_match_5, csl_wild_card)
CSL_DF = load_csl()
RELAYS_DF = pd.read_csv("csl_relays.csv", encoding="utf-8-sig")
RELAYS_DF["match"] = RELAYS_DF["meet"].map(meet_key)

MATCHES = ["csl_match_3", "csl_match_5", "csl_wild_card"]

# First day of each meet. Only swims strictly before this date are used to predict it.
# Match #3 is dated Oct 4 in csl_relays.csv but Oct 2 in the swims CSV, so use Oct 2
# to keep that meet's own swims out.
MEET_DATES = {
    "csl_match_3": "2026-10-02",
    "csl_match_5": "2026-10-16",
    "csl_wild_card": "2026-11-05",
}

# This season's swims (non-taper, from this date up to the meet) are preferred over all others
SEASON_START = "2026-09-01"

# Otherwise use the fastest swim within this many days before the meet
RECENT_WINDOW_DAYS = 365

# Per-swimmer taper slowdowns are shrunk toward the team median with this many pseudo-seasons
SLOWDOWN_SHRINK_K = 1

# Long course (LCM) and short course meters (SCM) times are converted to yards (SCY).
# Meter distance events map to the nearest yard event.
METERS_TO_YARDS_EVENT = {"400 Free": "500 Free", "800 Free": "1000 Free", "1500 Free": "1650 Free"}
# Conversion factors are fitted only on swims before this date, so no meet's own swims are used
FACTOR_FIT_CUTOFF = "2026-09-01"


def fit_course_factors(swims: pd.DataFrame, cutoff: str = FACTOR_FIT_CUTOFF) -> dict[str, dict[str, float]]:
    """{"LCM": {scy_event: factor}, "SCM": {...}}, with SCY time ~= meters time * factor.

    LCM factor for an event = median SCY/LCM ratio of each swimmer's best time in both
    courses within the same season and the same rest level (taper vs not). Events with
    fewer than 5 such pairs use the median over all events.
    There are too few SCM swims to fit per event, so SCM factor = LCM factor / k,
    where k = median SCM/LCM ratio over paired swims (SCM is a few % faster than LCM).
    100 IM (no LCM event) uses the 200 IM factor.
    """
    df = swims[swims["date"] < cutoff].copy()
    df["scy_event"] = df["event"].replace(METERS_TO_YARDS_EVENT)
    df["taper"] = df["label"].eq("taper")
    best = df.groupby(["swimmer", "scy_event", "season", "taper", "course"])["seconds"].min().unstack("course")

    lcm_pairs = best.dropna(subset=["SCY", "LCM"])
    ratios = (lcm_pairs["SCY"] / lcm_pairs["LCM"]).groupby(level="scy_event")
    pooled = float((lcm_pairs["SCY"] / lcm_pairs["LCM"]).median())
    lcm = {e: float(r.median()) if len(r) >= 5 else pooled for e, r in ratios}
    lcm["100 IM"] = lcm.get("200 IM", pooled)

    scm_lcm = best.dropna(subset=["SCM", "LCM"])
    k = float((scm_lcm["SCM"] / scm_lcm["LCM"]).median())
    scm = {e: f / k for e, f in lcm.items()}
    return {"LCM": lcm, "SCM": scm, "_pooled": {"LCM": pooled, "SCM": pooled / k}}


COURSE_FACTORS = fit_course_factors(SWIMS)


def fit_taper_slowdowns(
    swims: pd.DataFrame, cutoff: str = FACTOR_FIT_CUTOFF, k: float = SLOWDOWN_SHRINK_K
) -> tuple[dict[str, float], float]:
    """({swimmer: slowdown}, team slowdown): how much slower each swimmer's in-season
    swims are than their taper swims (0.015 = 1.5%), measured season by season.

    1. Within one season and course, for each event: T = best taper time that season,
       I = best in-season time from before that taper swim (the build-up to it).
       Event ratio r = I / T.
    2. Season value = median of log(r) over that season's events (and courses).
    3. Swimmer value m_i = mean of their season values over n_i seasons.
    4. Shrink toward the team value m (median over all swimmer-seasons), so swimmers
       with one or two seasons aren't trusted too much:
           log(1 + slowdown_i) = (n_i * m_i + k * m) / (n_i + k)
    Clipped at 0 (a taper swim is never predicted slower than in-season).
    """
    df = swims[swims["date"] < cutoff].copy()
    taper = df[df["label"] == "taper"]
    keys = ["swimmer", "season", "course", "event"]
    # Best taper swim per swimmer/season/course/event, with its date
    best_taper = taper.loc[taper.groupby(keys)["seconds"].idxmin(), keys + ["seconds", "date"]]
    in_season = df[df["label"] != "taper"].merge(
        best_taper.rename(columns={"seconds": "taper_time", "date": "taper_date"}), on=keys
    )
    in_season = in_season[in_season["date"] < in_season["taper_date"]]
    pairs = in_season.groupby(keys).agg(in_time=("seconds", "min"), taper_time=("taper_time", "first"))
    pairs["log_r"] = np.log(pairs["in_time"] / pairs["taper_time"])

    seasons = pairs.groupby(["swimmer", "season"])["log_r"].median()
    team = float(seasons.median())
    per = seasons.groupby(level="swimmer").agg(["mean", "size"])
    slowdowns = {
        s: max(0.0, float(np.exp((row["size"] * row["mean"] + k * team) / (row["size"] + k)) - 1))
        for s, row in per.iterrows()
    }
    return slowdowns, max(0.0, float(np.exp(team) - 1))


TAPER_SLOWDOWNS, TEAM_TAPER_SLOWDOWN = fit_taper_slowdowns(SWIMS)


def converted_swims(swims: pd.DataFrame, factors: dict = COURSE_FACTORS) -> pd.DataFrame:
    """LCM and SCM swims converted to SCY-equivalent times (course set to "SCY")."""
    df = swims[swims["course"].isin(["LCM", "SCM"])].copy()
    df["event"] = df["event"].replace(METERS_TO_YARDS_EVENT)
    df["seconds"] = [
        t * factors[c].get(e, factors["_pooled"][c])
        for t, c, e in zip(df["seconds"], df["course"], df["event"])
    ]
    df["course"] = "SCY"
    return df

rng = np.random.default_rng()

# Men's individual events in meet order (Skins/relays excluded)
MEN_INDIVIDUAL_EVENT_OBJS = [e for e in EVENTS if e.gender == Gender.MEN and e.kind == Kind.INDIVIDUAL]
MEN_INDIVIDUAL_EVENTS = [e.name for e in MEN_INDIVIDUAL_EVENT_OBJS]


# Related events a missing CSL event can be predicted from (same stroke, neighbouring
# distance; IM from IM). All times are SCY or converted to SCY.
EVENT_SOURCES = {
    "50 Free": ["100 Free"],
    "100 Free": ["50 Free", "200 Free"],
    "200 Free": ["100 Free", "500 Free"],
    "500 Free": ["200 Free", "1000 Free", "1650 Free"],
    "100 Back": ["50 Back", "200 Back"],
    "200 Back": ["100 Back"],
    "100 Breast": ["50 Breast", "200 Breast"],
    "200 Breast": ["100 Breast"],
    "100 Fly": ["50 Fly", "200 Fly"],
    "200 Fly": ["100 Fly"],
    "100 IM": ["200 IM"],
    "200 IM": ["100 IM", "400 IM"],
}


def fit_event_ratios(swims: pd.DataFrame, cutoff: str = FACTOR_FIT_CUTOFF) -> dict[tuple[str, str], tuple[float, float]]:
    """{(target, source): (ratio, spread)}, with target time ~= source time * ratio.

    For each swimmer, season and rest level (taper or not), take the best time in both
    events; ratio = median of target/source over those pairs. spread = robust standard
    deviation of log(target/source) (1.4826 * median absolute deviation), i.e. roughly the
    typical % error of the prediction. Pairs with fewer than 5 swimmers are skipped.
    """
    df = pd.concat([swims[swims["course"] == "SCY"], converted_swims(swims)])
    df = df[df["date"] < cutoff].copy()
    df["taper"] = df["label"].eq("taper")
    best = df.groupby(["swimmer", "season", "taper", "event"])["seconds"].min().unstack("event")
    ratios = {}
    for target, sources in EVENT_SOURCES.items():
        for source in sources:
            if target not in best or source not in best:
                continue
            pairs = best[[target, source]].dropna()
            if len(pairs) < 5:
                continue
            log_r = np.log(pairs[target] / pairs[source])
            med = float(log_r.median())
            ratios[(target, source)] = (float(np.exp(med)), 1.4826 * float((log_r - med).abs().median()))
    return ratios


EVENT_RATIOS = fit_event_ratios(SWIMS)


def meet_roster(match: str) -> set[str]:
    """Stanford men who swam in `match` (any individual event, Skins, or relay leg)."""
    ind = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & (CSL_DF["team"] == "Stanford")]
    rel = RELAYS_DF[(RELAYS_DF["match"] == match) & (RELAYS_DF["gender"] == "Men")
                    & (RELAYS_DF["team"] == "Stanford")]
    return set(ind.iloc[:, 0]) | set(rel[["leg 1", "leg 2", "leg 3", "leg 4"]].values.ravel())


def base_times(
    match: str, cross_event: bool = True, window_days: int = RECENT_WINDOW_DAYS,
) -> dict[str, dict[str, float]]:
    """{swimmer: {event: base time}} for the Stanford men on `match`'s roster.

    Uses only swims from before the meet date. LCM/SCM swims are converted to yards
    (converted_swims) and treated like SCY swims. Taper swims (meet_labels.csv) are
    slowed by the swimmer's own TAPER_SLOWDOWNS percentage; in-season swims are used as is.
    Base time is the first of these that exists:
      1. this season (non-taper swims since SEASON_START): the fastest
      2. the fastest adjusted time within `window_days` before the meet
      3. the fastest adjusted time ever
    If cross_event, a men's CSL individual event with no time is then predicted from a
    related event: that event's base time * EVENT_RATIOS ratio, using the related event
    with the smallest spread (no chaining).
    No time at all = not eligible.
    """
    roster = meet_roster(match)
    swims = SWIMS[(SWIMS["date"] < MEET_DATES[match]) & SWIMS["swimmer"].isin(roster)]
    swims = pd.concat([converted_swims(swims), swims[swims["course"] == "SCY"]])
    taper = swims["label"] == "taper"
    slowdown = swims["swimmer"].map(TAPER_SLOWDOWNS).fillna(TEAM_TAPER_SLOWDOWN)
    swims["adjusted"] = swims["seconds"] * np.where(taper, 1 + slowdown, 1.0)
    window_start = str((pd.Timestamp(MEET_DATES[match]) - pd.Timedelta(days=window_days)).date())
    swims["this_season"] = (swims["date"] >= SEASON_START) & ~taper
    swims["recent"] = swims["date"] >= window_start

    times: dict[str, dict[str, float]] = {s: {} for s in roster}
    for (s, event), group in swims.groupby(["swimmer", "event"]):
        for mask in (group["this_season"], group["recent"]):
            if mask.any():
                group = group[mask]
                break
        times[s][event] = float(group["adjusted"].min())
    if cross_event:
        for s in roster:
            direct = dict(times[s])
            for target in MEN_INDIVIDUAL_EVENTS:
                if target in direct:
                    continue
                options = [(EVENT_RATIOS[(target, src)], src) for src in EVENT_SOURCES[target]
                           if src in direct and (target, src) in EVENT_RATIOS]
                if options:
                    (ratio, _), src = min(options, key=lambda o: o[0][1])
                    times[s][target] = direct[src] * ratio
    return times


# ---------------------------------------------------------------------------
# Fatigue
# ---------------------------------------------------------------------------
# Each race adds FATIGUE_PER_RACE to a swimmer's fatigue; fatigue halves every
# FATIGUE_HALF_LIFE_MIN minutes of meet time. A race's time penalty is the swimmer's
# fatigue just before it (0.01 = 1% slower). Rest is measured on a meet clock built
# from all 30 events, so a 500 Free in between gives more rest than a 100 Breast.
# Fitted on all 8 CSL meets (all teams, both genders): 1,238 individual swims by swimmers
# who swam the same event at 2+ meets; log(time) = swimmer-event effect + per_race * unit
# penalty, grid over half-life. Best fit: 10 min, 3.0% (SE 1.1%); 15 min / 1.8% and
# 20 min / 1.2% fit almost as well.
FATIGUE_PER_RACE = 0.03
FATIGUE_HALF_LIFE_MIN = 10.0
CHANGEOVER_MIN = 2.0          # time between events (introductions, clearing lanes)
SKINS_ROUND_GAP_MIN = 3.0     # rest between Skins / Super Skins rounds
SKINS_ROUNDS = 4


def _typical_race_minutes() -> dict[tuple[str, str], float]:
    """{(gender, event name): typical duration of the race in minutes}, from all 8 CSL meets.

    Duration = median CSL time * 1.05 (the heat lasts until the last swimmer finishes).
    Skins / Super Skins = one round's duration.
    """
    all_csl = load_csl(team=None)
    all_csl = all_csl[all_csl["time"].notna()]
    out = {}
    for (gender, event), g in all_csl.groupby(["gender", "event"]):
        name = "Skins" if event.startswith("Skins") else event
        out.setdefault((gender, name), []).extend(g["time"].tolist())
    rel = RELAYS_DF.assign(time=pd.to_numeric(RELAYS_DF["time"], errors="coerce"))  # DQ etc. -> NaN
    rel = rel[rel["time"].notna()]
    for (gender, event), g in rel.groupby(["gender", "event"]):
        out[(gender.lower(), event)] = g["time"].tolist()
    return {k: float(np.median(v)) * 1.05 / 60 for k, v in out.items()}


def event_start_minutes() -> dict[tuple[str, str], float]:
    """{(gender, event name): start time in minutes from the start of the meet}, all 30 events."""
    race = _typical_race_minutes()
    starts, clock = {}, 0.0
    for e in EVENTS:
        gender = "men" if e.gender == Gender.MEN else "women"
        starts[(gender, e.name)] = clock
        one = race[(gender, e.name)]
        if e.kind in (Kind.SKINS, Kind.SUPER_SKINS):
            clock += SKINS_ROUNDS * one + (SKINS_ROUNDS - 1) * SKINS_ROUND_GAP_MIN + CHANGEOVER_MIN
        else:
            clock += one + CHANGEOVER_MIN
    return starts


EVENT_START_MIN = event_start_minutes()


def fatigue_penalties(
    lineup: list[tuple[str, ...]], per_race: float = FATIGUE_PER_RACE,
    half_life: float = FATIGUE_HALF_LIFE_MIN,
) -> list[dict[str, float]]:
    """For each men's individual event, {swimmer: time penalty} (0.01 = 1% slower).

    Walks the lineup in meet order. For each swimmer: fatigue decays by
    0.5 ** (minutes since their last race / half_life); the penalty for this race is
    the fatigue at its start; then the race adds per_race. Relays and Skins swims are
    not counted (they aren't in the lineup yet).
    """
    fatigue: dict[str, tuple[float, float]] = {}  # swimmer -> (fatigue, clock at last update)
    out = []
    for event, pair in zip(MEN_INDIVIDUAL_EVENTS, lineup):
        start = EVENT_START_MIN[("men", event)]
        penalties = {}
        for s in pair:
            f, t = fatigue.get(s, (0.0, start))
            f *= 0.5 ** ((start - t) / half_life)
            penalties[s] = f
            fatigue[s] = (f + per_race, start)
        out.append(penalties)
    return out


def predict_time(base: float, noise: float = 0.01) -> float:
    """Base time plus Gaussian noise; noise is the standard deviation as a fraction of the time."""
    return base * (1 + rng.normal(0, noise))


def eligible_swimmers(times: dict[str, dict[str, float]], event: str, counts: dict[str, int]) -> list[str]:
    """Swimmers with a time in `event` who still have < MAX_INDIVIDUAL_EVENTS events."""
    return [s for s in times if event in times[s] and counts.get(s, 0) < MAX_INDIVIDUAL_EVENTS]


def greedy_lineup(
    times: dict[str, dict[str, float]], start: int = 0, counts: dict[str, int] | None = None,
) -> list[tuple[str, ...]]:
    """Greedy policy: for each men's individual event in meet order, enter the two
    fastest swimmers (by base time) who still have < MAX_INDIVIDUAL_EVENTS events.

    times:  {swimmer: {event: base time}}, e.g. base_times(match).
    start:  index into MEN_INDIVIDUAL_EVENTS to start from (default: the whole meet).
    counts: individual events each swimmer has already swum (default: none).
    Returns one tuple per event from `start` on. Swimmers with no time in an event are
    not considered for it. If fewer than two are eligible, the tuple is shorter.
    """
    counts = dict(counts or {})
    lineup = []
    for event in MEN_INDIVIDUAL_EVENTS[start:]:
        eligible = eligible_swimmers(times, event, counts)
        picks = sorted(eligible, key=lambda s: times[s][event])[:2]
        for s in picks:
            counts[s] = counts.get(s, 0) + 1
        lineup.append(tuple(picks))
    return lineup


def fatigue_greedy_lineup(
    times: dict[str, dict[str, float]], per_race: float = FATIGUE_PER_RACE,
    half_life: float = FATIGUE_HALF_LIFE_MIN,
) -> list[tuple[str, ...]]:
    """Fatigue-aware greedy baseline: like greedy_lineup, but ranks swimmers by their
    expected time including fatigue from its own earlier picks.

    For each men's individual event in meet order: each eligible swimmer's fatigue decays
    by 0.5 ** (minutes since their last race / half_life) (same meet clock and rule as
    fatigue_penalties); rank by base time * (1 + fatigue); enter the two fastest; each
    adds per_race to its fatigue. Still one step at a time: it never holds a swimmer back
    for a later event.
    """
    counts: dict[str, int] = {}
    fatigue: dict[str, tuple[float, float]] = {}  # swimmer -> (fatigue, clock at last race)
    lineup = []
    for event in MEN_INDIVIDUAL_EVENTS:
        start = EVENT_START_MIN[("men", event)]

        def current(s: str) -> float:
            f, t = fatigue.get(s, (0.0, start))
            return f * 0.5 ** ((start - t) / half_life)

        eligible = eligible_swimmers(times, event, counts)
        picks = sorted(eligible, key=lambda s: times[s][event] * (1 + current(s)))[:2]
        for s in picks:
            fatigue[s] = (current(s) + per_race, start)
            counts[s] = counts.get(s, 0) + 1
        lineup.append(tuple(picks))
    return lineup


def actual_lineup(match: str) -> list[tuple[str, ...]]:
    """Stanford's real men's individual-event lineup in `match`, in MEN_INDIVIDUAL_EVENTS order."""
    df = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & (CSL_DF["team"] == "Stanford")]
    return [tuple(df.loc[df["event"] == event].iloc[:, 0]) for event in MEN_INDIVIDUAL_EVENTS]


def opponent_entries(match: str) -> dict[str, list[tuple[str, str, float | None]]]:
    """{event: [(team, swimmer, actual CSL time), ...]} for the non-Stanford men in `match`.

    A missing time (NaN) is returned as None, which score_race treats as DNS/DSQ.
    """
    df = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men") & (CSL_DF["team"] != "Stanford")]
    out: dict[str, list] = {}
    for r in df.itertuples(index=False):
        t = None if pd.isna(r.time) else float(r.time)
        out.setdefault(r.event, []).append((r.team, r[0], t))
    return out


def simulate_meet(
    stanford_lineup: list[tuple[str, ...]], match: str, times: dict[str, dict[str, float]],
    n_sims: int = 1000, noise: float = 0.01, fatigue: bool = True,
) -> float:
    """Average Stanford men's individual-event points in `match` over `n_sims` simulations.

    stanford_lineup: one tuple of swimmers per event in MEN_INDIVIDUAL_EVENTS order
                     (e.g. the output of greedy_lineup()).
    match:           "csl_match_3", "csl_match_5", or "csl_wild_card".
    times:           base_times(match); the same predictions for every lineup.

    Stanford swimmers: base time * (1 + fatigue penalty) + noise. A swimmer with no
    base time in an event is treated as a no-show (DNS).
    Opponents: their actual time in that CSL match + the same noise (no fatigue added:
    their actual times already include whatever fatigue they had).
    Each event's n_sims races are scored at once with csl_rules.score_race_batch
    (places, ties, jackpots; identical to score_race race by race).
    """
    opponents = opponent_entries(match)
    penalties = fatigue_penalties(stanford_lineup) if fatigue else [{} for _ in stanford_lineup]
    totals = np.zeros(n_sims)
    for event, pair, pen in zip(MEN_INDIVIDUAL_EVENT_OBJS, stanford_lineup, penalties):
        cols, teams = [], []
        for s in pair:
            base = times.get(s, {}).get(event.name)
            cols.append(np.full(n_sims, np.nan) if base is None
                        else base * (1 + pen.get(s, 0.0)) * (1 + rng.normal(0, noise, n_sims)))
            teams.append("Stanford")
        for team, _, t in opponents.get(event.name, []):
            cols.append(np.full(n_sims, np.nan) if t is None else t * (1 + rng.normal(0, noise, n_sims)))
            teams.append(team)
        pts = score_race_batch(teams, np.column_stack(cols), INDIVIDUAL_POINTS, jackpot_threshold(event))
        totals += pts[:, : len(pair)].sum(1)
    return float(totals.mean())


if __name__ == "__main__":
    for match in MATCHES:
        times = base_times(match)
        lineup = greedy_lineup(times)
        actual = actual_lineup(match)
        print(f"\n=== {match} (swims before {MEET_DATES[match]}, roster of {len(times)}) ===")
        print(f"{'event':<11} {'greedy':<50} actual")
        for event, pair, real_pair in zip(MEN_INDIVIDUAL_EVENTS, lineup, actual):
            print(f"{event:<11} {', '.join(pair):<50} {', '.join(real_pair)}")
        missing = [(s, e) for e, pair in zip(MEN_INDIVIDUAL_EVENTS, actual) for s in pair
                   if e not in times[s]]
        if missing:
            print(f"Actual-lineup entries with no prior time (simulated as DNS): {missing}")

        baseline = simulate_meet(actual, match, times)
        greedy = simulate_meet(lineup, match, times)
        real = CSL_DF[(CSL_DF["match"] == match) & (CSL_DF["gender"] == "men")
                      & (CSL_DF["team"] == "Stanford") & CSL_DF["event"].isin(MEN_INDIVIDUAL_EVENTS)]["points"].sum()
        print(f"real result {real:6.1f} | actual lineup sim {baseline:6.1f} | greedy sim {greedy:6.1f}")
