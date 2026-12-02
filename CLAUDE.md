# CSL Lineup Generator (CS 238 final project)

Daniel Li and Ethan Harrington. Goal: choose Stanford's lineup for College Swimming League (CSL) meets to maximize expected team points against known opponents, framed as an MDP and solved with planning (greedy → rollout → MCTS).

## CSL rules (official rulebook, Competition Format v7.1)
- 4 teams per meet. Each team brings 14 men and 14 women.
- 30 events, 15 per gender, women first in each pair. Order: 200 Back, 200 Breast, 500 Free, 4x50 Free Relay, 200 Fly, 100 IM, 100 Back, 100 Free, Skins, 200 IM, 100 Breast, 50 Free, 100 Fly, 200 Free, Super Skins.
- 2 entries per team per event (2 swimmers or 2 relay teams), 8 lanes.
- Per-swimmer limits: max 3 individual events and max 2 relays. Super Skins counts as a relay. Skins counts toward nothing.
- Points: individual 9-7-6-5-4-3-2-1, relays 18-14-12-10-8-6-4-2. Ties share the average of the tied places.
- Jackpot: if the winner beats a finisher from another team by >= the event threshold, the winner takes that finisher's points. DSQ/DNS points always go to the winner (nobody gets them if the winner is a teammate).
- Skins / Super Skins: elimination rounds 8 → 6 → 4 → 2; points every round (paying 8, 6, 4, 2 places). Skins entrants and stroke are chosen live during the meet, not in the submitted lineup.
- Skins stroke: the school that wins the gender's 4x50 Free Relay picks it (free / back / breast / fly; same stroke in all 4 rounds); default fly if no pick (5.8.3). Relay and Super Skins points are split among the 4 swimmers (doesn't matter for team totals).
- **Not verified (rulebook text unavailable: the SwimSwam rules article is paywalled, the Virginia primer doesn't cover it):** what must be in the submitted lineup, and the strategic-substitution rules. Assumed (constants in `csl_rules.py`, easy to change): individual events, both 4x50 Free Relays (legs + order) and both Super Skins relays submitted before the meet; Skins entrants chosen live once the stroke is known; up to `MAX_STRATEGIC_SUBS = 2` substitutions per gender, made after the stroke is known, for later events (individual events and Super Skins legs); the incoming swimmer's swim counts toward their limits. With exactly two relay events (free relay + Super Skins) and one relay per swimmer per event, the 2-relay limit never binds.
- Note: in 3 of 336 official races the margin exactly equalled the jackpot threshold and no jackpot was given; 3 other exact-threshold cases did get one. The code follows the rulebook (>=).

## Files
- `csl_rules.py`: rules as constants, plus `score_race(entries, table, threshold)`, `score_race_batch(teams, times, table, threshold)` (the same rules vectorised over many simulated races with NumPy; the self-check `python csl_rules.py` confirms it matches `score_race` exactly on about 48,000 random races with ties, jackpots and DNS; jackpots and DNS transfers are computed for all entries at once with `einsum`) and `jackpot_threshold(event)`. Re-scoring all 336 real races from recorded times reproduces 333 of them (the 3 misses are the exact-threshold cases above). Do not change rules elsewhere; everything reads from here.
- `load_data.py`: loads data.
  - `build_times(df, course, exclude_labels)` → `times[swimmer][event]`, list of times in seconds, oldest first, one course. Drops taper-meet swims by default (`exclude_labels=("taper",)`).
  - `load_meet_labels()` → `{meet name: label}` from `meet_labels.csv`.
  - `csl[match][school][gender][swimmer][event]` → CSL times.
  - `lineups[match][school][gender][event]` → swimmers each team entered (Stanford excluded by default; pass `exclude=()` to include it).
  - Match keys: `csl_match_3`, `csl_match_5`, `csl_wild_card`, etc.
- `first_model.py`: run with `uv run python first_model.py` (a few seconds). Prints each meet's greedy vs actual lineup, any actual-lineup entries with no prior time, and the results table. If names print garbled on Windows, set `$env:PYTHONIOENCODING="utf-8"` first.
  - Constants: `MATCHES`, `MEET_DATES` (cut-offs), `SEASON_START`, `RECENT_WINDOW_DAYS`, `SLOWDOWN_SHRINK_K`, `FACTOR_FIT_CUTOFF`, `METERS_TO_YARDS_EVENT`, `EVENT_SOURCES`, `FATIGUE_PER_RACE` (per 100), `FATIGUE_DISTANCE_EXP` (`race_load(event)`), `FIFTY_FATIGUE_FRACTION` (`fifty_fraction()`), `FATIGUE_HALF_LIFE_MIN`, `CHANGEOVER_MIN`, `SKINS_ROUND_GAP_MIN`.
  - Meet clock: `EVENT_START_MIN` (`event_start_minutes`), `RACE_MIN` (typical race lengths), `round_start(event, r)`; fatigue: `fatigue_penalties(lineup, fixed=...)`, `fatigue_at(lineup, queries, fixed=...)` (fatigue at any (minute, swimmer)); fixed relay/Skins/Super Skins swims: `fixed_swims(match)` (cached), `super_skins_rounds(match)`, `FIFTY_FATIGUE_FRACTION`.
  - Fitted at import: `COURSE_FACTORS` (`fit_course_factors`), `TAPER_SLOWDOWNS` / `TEAM_TAPER_SLOWDOWN` (`fit_taper_slowdowns`), `EVENT_RATIOS` (`fit_event_ratios`).
  - `meet_roster(match)`, `converted_swims(df)`, `base_times(match)` → `{swimmer: {event: base time}}`.
  - `greedy_lineup(times)`, `fatigue_greedy_lineup(times, per_race)`, `actual_lineup(match)`, `opponent_entries(match)`, `simulate_meet(lineup, match, times)`.
- `rollout.py`: rollout policy. Run with `uv run python rollout.py` (a few seconds per meet). Prints the top-3 Q values per event, rollout vs greedy vs actual lineups, and the evaluation table.
  - `EventScorer(match, times, n_sims, seed)`: Stanford's points per event on a fixed set of draws (common random numbers), cached by (event, pair, fatigue penalties). `.extra(lineup)` = relay + Skins + Super Skins points (`relays_skins.RelaySkinsScorer`, its own draws) when `SCORE_RELAYS_SKINS` is True (default); added to rollout's Q, MCTS's leaf values and `evaluate`.
  - `rollout_lineup(match, times, n_sims=200)`, `evaluate(lineups, match, times)` (5,000 fresh draws, the same for every lineup, seed different from rollout's).
- `mcts.py`: MCTS policy. Run with `uv run python mcts.py` (about 1 min). Compares actual / greedy / rollout / MCTS at 100, 1,000 and 10,000 iterations (plus mean backup at 10,000) on 5,000 fresh draws, with timings and the events where each lineup differs from greedy.
  - `MCTSPlanner(match, times, n_sims=200, seed=0, per_race, top=6, c=√2, backup="max")`, `mcts_lineup(match, times, iterations=1000, ...)`.
- `relays_skins.py`: scores the men's 4x50 Free Relay, Skins and Super Skins with Stanford's actual entrants but lineup-dependent fatigue (see Current model). `RelaySkinsScorer(match, times, n_sims, seed)`, `.points(lineup)` → per event, `.total(lineup)`; `fit_exchange_gain()`.
- `fatigue_sweep.py`: per-race fatigue 0–5% in 0.25% steps (half-life fixed at 10 min). At each level fatigue-aware greedy, rollout and MCTS (1,000 iterations) are re-optimised; greedy and the actual lineup are fixed; all scored at that level on the same 5,000 fresh draws (totals include relay/Skins points). The 63 (meet, level) runs run in parallel on all CPU cores (`ProcessPoolExecutor`); results don't depend on the number of workers. Writes `fatigue_sweep.csv` and `fatigue_sweep_lineups.csv` (with `mcts` and `fatigue_greedy` columns). About 1.5–2 min (20 s without relay/Skins points).
- `plot_fatigue_sweep.py`: reads `fatigue_sweep.csv`, writes `fig_fatigue_points`, `fig_fatigue_loss`, `fig_fatigue_gain` (.png and .pdf for LaTeX). matplotlib was added to the project for this.
- `show_lineup_changes.py`: reads both sweep CSVs; writes `lineup_changes.md` (per meet, fatigue ranges where rollout keeps the same lineup and each event where it differs from greedy: who comes in for whom) and `fig_lineup_changes` (grid of events × fatigue levels, cells filled where rollout's pair differs from greedy's).
  - Pattern: at low fatigue rollout matches greedy or makes one swap. As fatigue rises it swaps more events, mostly breaking up back-to-back swims (e.g. Tan's 50 Free → 100 Fly, Harrington's 100 IM / 100 Free, Wiener's 100 IM → 100 Back → 200 IM) and handing those events to rested swimmers (Holmes, Kiær Sørensen, Kravchenko, Foucu, Ntoumas, Carvalho). At the fitted 3%: Match #3 1 swap, Match #5 2, Wild Card 3.
- `fixed_swims_report.py`: relays/Skins report. Prints each meet's fixed relay/Skins/Super Skins swims; evaluates actual / greedy / fatigue-aware greedy / rollout / MCTS 1,000 under four settings (individual only; relay/Skins scored with a 50 = 1.0 / 0.5 / 0.38 of a race), with the relay / Skins / Super Skins breakdown and the real totals; shows the fatigue fixed swims add to individual races and what the planners changed. Runs in parallel, about 30 s.
- `skins_strokes.py`: Skins stroke model. Run `uv run python skins_strokes.py` (a few seconds): per-choice table for the 16 real Skins choices, log-likelihood per temperature, P(stroke | team) for Stanford's meets. `estimated_50s`, `best_two`, `strengths`, `eliminate` (vectorised 4-round elimination), `fit_temperature`, `stroke_given_team(match, temp)`.
- `full_model.py`: the full model (see "Full model"). `FullScorer` (free relay with winner per draw, Skins per stroke, Super Skins, individual events; common random numbers), `phase_a` / `post_value` (fatigue before / after Skins), `best_response`, `Planner` (`leaf_value`, `greedy`, `rollout`, `mcts`), `evaluate`, `free_candidates`, `ss_candidates`, `coaches_relays`, `actual_skins`.
- `full_model_report.py`: evaluates coaches / coaches + best response / old MCTS / greedy / rollout / MCTS (full) for 3 stroke-model temperatures, in parallel (about 7 min). Writes `full_model_results.csv` and `full_model_plans.md` (relay legs and, per stroke, Skins entrants and subs).
  - Also writes `full_model_plans.json` (fitted T: coaches / greedy / rollout / MCTS plans), read by `meet_runthrough.py`.
- `meet_runthrough.py`: run-throughs of the final lineups (about 1 min with saved plans). Run `uv run python meet_runthrough.py`. Writes:
  - `meet_runthrough.pdf`: realism check page; per meet the final plan, responses per stroke, expected points per event (final vs coaches vs real), then one complete simulated meet (the draw nearest the median Stanford total) lane by lane: times, places, points, fatigue, relay winner → stroke → response, Skins and Super Skins round by round.
  - `meet_runthrough_expected.csv` (per meet / lineup / event: predicted times with fatigue, expected points, 10–90%, real points), `meet_runthrough_example.csv` (every lane of the simulated meets), `meet_runthrough_calibration.csv` (coaches' lineup: real points vs simulated distribution per event, PIT, DSQ flag).
  - `breakdown(ev, plan, stroke, response)` → per-event points per draw; `example_meet(...)` rebuilds draw i lane by lane (its Stanford total matches the scorer's exactly).
- `meet_labels.csv`: every meet in the swims CSV labelled `taper`, `in_season` or `college_midseason_invite` (midseason invites count as in-season).
- `csl_results.csv`: all 8 CSL meets. Columns: swimmer name, event, team, time (seconds), place, points, meet, gender. Skins rounds are separate events, e.g. "Skins 50 Fly (R1)". Validated against official team scores. DSQ/DNS swims have no time.
- `csl_relays.csv`: relays and Super Skins with all 4 legs in order, plus meet dates.
- `stanford_men_all_swims_2019_2026.csv`, `curr_roster.txt`: Stanford men's full swim history (all courses, including pre-college club and international meets) and current roster. Data ends Oct 16, 2026 (no Wild Card swims).

## Stanford's CSL meets
- Match #3 (Oct 4, 2026 in `csl_relays.csv`, but Oct 2 in the swims CSV), Match #5 (Oct 16, 2026), Wild Card (Nov 5, 2026).
- Prediction cut-offs (`MEET_DATES`): Oct 2, Oct 16, Nov 5. Only swims strictly before the cut-off are used, so no meet is predicted from its own swims.
- Each meet's roster is the 14 Stanford men who swam it (individual events, Skins or relay legs; `meet_roster`). Go Nagaoka didn't swim CSL, so he is on no roster.
- Official Stanford men's totals (individual / all events): Match #3 129 / 254, Match #5 82 / 170, Wild Card 99.5 / 223.5. Super Skins was worth 56–88 men's points per meet.

## MDP formulation
- State: current event + each swimmer's remaining individual/relay events.
- Action: the pair of swimmers entered in the current event.
- Transition: deterministic. Move to the next event, decrement chosen swimmers' remaining events.
- Reward: Stanford's points in that event (random, because race times are random; estimated by simulation).
- Terminal: after the last event. Total reward = Stanford's total points.
- This is open-loop: the lineup is submitted before the meet. The MDP breaks the combinatorial lineup choice into a sequence of decisions. Closed-loop extensions: live Skins decisions, strategic substitutions.

## Current model (v1)
- Scope: the decisions are the men's individual events. Points scored: men's individual events + 4x50 Free Relay + Skins + Super Skins, with Stanford's ACTUAL relay legs, Skins entrants/stroke and Super Skins legs (not chosen yet), so those points depend on the lineup only through fatigue.
- Time prediction (`base_times(match)`), the same for greedy and the actual lineup. Only swims before the meet's cut-off. All courses are used:
  - **Course conversion:** LCM/SCM times are converted to yards with a per-event factor (SCY ≈ meters time × factor). The LCM factor is the median SCY/LCM ratio of each swimmer's best times in both courses in the same season and rest level (about 0.85 for back/breast/IM, 0.87 for sprint free/fly). There are too few SCM swims to fit per event, so SCM factor = LCM factor / 0.967 (SCM runs about 3.3% faster than LCM). 400/800/1500 m Free map to 500/1000/1650 yd Free; SCM 100 IM uses the 200 IM factor.
  - **Taper slowdown per swimmer, season by season:** taper swims are slowed by the swimmer's own percentage. Within one season and course, for each event: best taper time T, and best in-season time I from before that taper swim (the build-up to it); ratio I/T. Season value = median log ratio over that season's events. Swimmer value m_i = mean over their n_i seasons, shrunk toward the team median m with k = 1 pseudo-season: log(1+s_i) = (n_i·m_i + m)/(n_i + 1). Clipped at 0. Team median 2.0%; roster values 0.9% (Tan) to 3.4% (Carvalho).
  - **Which time:** (1) the fastest of this season's non-taper swims (since Sept 1, 2026); else (2) the fastest adjusted time (taper swims slowed) in the 12 months before the meet; else (3) the fastest adjusted time ever.
  - **Cross-event prediction:** if a CSL event still has no time, predict it from a related event (same stroke, neighbouring distance; IM from IM): related time × ratio. The ratio is the median target/source over swimmer-season pairs; use the related event with the smallest spread (robust std of the log ratio, 1.6–4.9%). No chaining.
  - **100 IM from the 50s (`IM_FROM_FIFTIES`, `_im_estimate`):** most roster 100 IM times are age-group swims from 2019–2021, and the 200 IM route predicted Harrington and Kiær Sørensen ~10% slow. Now a 100 IM time older than the 12-month window is dropped, and a missing 100 IM = ratio × sum of the swimmer's 50 Fly + Back + Breast + Free (direct, or filled from the 100 of that stroke). Fitted like the other ratios: 0.544, spread 3.4% (25 swimmer-seasons). With a stroke missing, the available 2–3 stroke subset with the smallest spread (e.g. fly + free 1.181 for Kiær Sørensen); only if no 50s, the old 100 IM time, then the 200 IM × 0.473. `base_times(..., im_from_fifties=False)` gives the old rule.
    - Harrington (Match #3) +10.1% → +1.0%, Kiær Sørensen (Wild Card) +9.2% → +2.8%; old 100 IMs like Foucu 65.7 / Kravchenko 60.3 become 51–52.
  - All factors, ratios and slowdowns are fitted only on swims before Sept 1, 2026.
  - Accuracy on Stanford's 72 actual CSL entries: median error 1.17%, mean bias −0.31% (before fatigue), 1 entry off by >4% (Carvalho's 500 Free, +4.7%). Before the 100 IM rule: 1.24%, −0.10%, 3 entries.
- **Fatigue** (`fatigue_penalties(lineup, fixed=fixed_swims(match))`, applied to Stanford swimmers in `simulate_meet`, `rollout.py` and `mcts.py`; `fatigue=False` turns it off in `simulate_meet`):
  - Meet clock (`EVENT_START_MIN`): all 30 events in order. Each lasts its typical race time (median CSL time × 1.05, so the last swimmer finishes) + 2 min changeover. Skins / Super Skins = 4 rounds with 3 min between rounds. The men's events start about 5–11 min apart, and the meet lasts about 2.5 h. So a 500 Free in between gives more rest than a 100 Breast.
  - Each swimmer has a fatigue level f (starts at 0). Before each race, f decays by 0.5^(minutes since their last race / half-life). The race's time penalty is f (time × (1 + f)). Then the race adds `FATIGUE_PER_RACE` × (distance / 100)^`FATIGUE_DISTANCE_EXP` (`race_load(event)`; exponent 0.5), so `FATIGUE_PER_RACE` is the fatigue from a 100: a 50 adds 0.71×, a 200 1.41×, the 500 2.24×. Back-to-back races stack.
  - Fitted on all 8 CSL meets (all teams, both genders). We used the 1,238 individual swims by swimmers who swam the same event at 2+ meets, comparing each swimmer only with themselves: log(time) = swimmer-event effect + per-race fatigue × penalty, with a grid over the half-life. Best fit: half-life 10 min, 3.0% per race (SE 1.1%). 15 min / 1.8% and 20 min / 1.2% fit almost as well; no recovery fits worse.
  - **Distance scaling (Daniel's idea: a 500 tires more than a 50).** Refitted with relay legs and Skins rounds of all teams also on each swimmer's clock (they explain a lot: SSE 569.6 → 519.6) and a grid over the exponent: 0.5 fits best at every half-life 10–45 min (half-life 10: 3.1% per 100, SE 0.3%; exponent 0 → 2.3%, 1 → 2.5% and clearly worse). Freeing the 50's load separately also gives ~0.71. Kept half-life 10 min / 3% per 100 at first; with the 50s on the clock, 15–30 min fit slightly better (20 min: 1.5% per 100). Exponent 0 reproduces the old model.
  - **Calibrated (current, see "Simulator calibration"): half-life 20 min, 1.5% per 100**, exponent 0.5, 50 = 0.71.
  - **Fixed relay and Skins swims (Stage 1, `fixed_swims(match)`):** Stanford's ACTUAL men's 4x50 Free Relay legs (both relays, from `csl_relays.csv`) and Skins rounds (each round a swimmer actually swam, from the "Skins 50 ... (R1)"–"(R4)" rows) are added to the fatigue clock as fixed swims. Relay leg k is placed (k − 1)/4 of a typical relay after the relay starts (minute ~33, just before the 200 Fly at 41); Skins round r at (r − 1) × (one round + 3 min) after Skins starts (rounds at ~74, 78, 81, 84; the 200 IM is at 91). Each is a 50 adding `fifty_fraction()` × `FATIGUE_PER_RACE`: `FIFTY_FATIGUE_FRACTION = None` (default) = the distance rule, 0.71; a number overrides it (1.0 = the earlier default, 0.38, 0 reproduces the individual-only model exactly). Super Skins legs (each actual round) are also fixed swims: they can't affect any individual event but tire the swimmers for later Super Skins rounds.
    - Applied to every lineup (actual, greedy, fatigue-aware greedy, rollout, MCTS) and inside the planners' state and expected-points table. No new decisions: relay legs count toward the relay limit and Skins toward nothing, so the individual-event choices and limits are unchanged.
    - Who: Match #3 relays Harrington, Tan, Kravchenko, Foucu / Wiener, Zhao, Kiær Sørensen, McFadden; Skins (breast) Li R1–R4, Ntoumas R1–R2. Match #5 relays Harrington, Tan, Foucu, Kiær Sørensen / Harland, Wiener, Zhao, McFadden; Skins (free) Foucu R1–R3, Tan R1. Wild Card relays Harrington, Tan, Kravchenko, Foucu / Wiener, Harland, Mueller, Ekk; Skins (back) Ekk R1–R4, Carvalho R1.
  - Opponents get no fatigue added, because their actual times already include it.
  - **The 1.0 default overstates fatigue from a 50.** Fitting `FIFTY_FATIGUE_FRACTION` to the round-to-round slowdowns in all CSL Skins (+1.6%, +2.0%, +1.3% vs round 1 at rounds 2–4, n = 96/64/33) and Super Skins (+1.0%, +1.1%, +1.5%) gives **0.38** (count-weighted least squares); at 1.0 the model predicts +2.4% / +4.3% / +5.8% (Skins). The default is now the distance rule's 0.71 (also what the repeat-swim refit prefers); 1.0 and 0.38 are run alongside.
- **Relay and Skins points** (`relays_skins.py`, added to every lineup's total and to rollout's Q / MCTS's leaf values):
  - Stanford 50s: base time in "50 Free / Back / Breast / Fly" (50 Back / Breast / Fly filled by cross-event prediction from the 100 if missing: `FIFTY_EVENTS`) × (1 + fatigue at that moment, `fatigue_at`) × (1 + 1% noise).
  - Relay = sum of 4 legs − exchange gain for legs 2–4. 4x50 Free: four 50 Free; Super Skins: back, breast, fly, free. Exchange gain fitted by `fit_exchange_gain()`: median of (predicted flat-start legs with fatigue − actual) / 3 over Stanford's completed round-1 relays at the three meets: 0.89 s at 3% / 10 min, 0.97 s with the calibrated fatigue (typical values 0.5–0.8 s; fitted on the meets being evaluated, but one constant shared by every lineup). With it, Stanford's 9 completed round-1 relays are predicted within about ±1.1% (sd), no bias; the predicted Super Skins round-to-round slowdown (+1.5 / +2.6 / +3.4%) is close to the real one (+0.4–1.7% in round 2 rising to +2.8–5.1% in round 4). Real relay splits aren't in the data, so individual 50s can't be checked directly.
  - Opponents: actual time + 1% noise; in a Skins / Super Skins round they didn't actually reach, their last actual round time × the typical round-to-round slowdown (`SKINS_ROUND_SLOWDOWN`, medians over all CSL meets). Actual opponent DSQs stay DSQs.
  - Skins / Super Skins: 4 elimination rounds simulated in order (8 → 6 → 4 → 2; the fastest advance); round r pays the first places of INDIVIDUAL_POINTS (Skins) or RELAY_POINTS (Super Skins), which reproduces 62 of 64 real Skins rounds. Stroke and entrants are the actual ones.
  - Simplifications: fixed swims are the actual relay legs / rounds even in a simulated meet where a Stanford swimmer goes out earlier or further; Stanford's actual relay DSQs (Match #3 and Wild Card B relays) are swum.
  - Cached per event, keyed by the fatigue of that event's Stanford swims (rounded to 4 decimals).
  - Without the fixed swims, fatigue barely changed the accuracy on the coaches' entries (bias −0.10% → −0.05%; their entries had at most 0.56% penalty, because the coaches spread swimmers out).
- Simulator noise (calibrated, see "Simulator calibration"): Stanford = base time × (1 + swimmer-day draw, sd 0.9%, shared by all of that swimmer's swims in a simulated meet) × (1 + per-swim draw, sd 1.5%) (`SWIMMER_DAY_NOISE`, `STANFORD_NOISE`; was 1% per swim, no shared part). No time = not eligible for greedy; an actual-lineup entry with no time is simulated as a DNS (none left after cross-event prediction).
- Opponents: fixed to the lineups they actually swam, given their actual times from that meet + 1% noise (`OPPONENT_NOISE`); opponents' estimated (counterfactual) Skins entrants get Stanford's 1.5% per-swim noise.
- Greedy policy (baseline): for each event in meet order, enter the two fastest eligible Stanford swimmers from that meet's roster (by base time, no noise) who still have individual events left. Deterministic, one lineup per meet.
- **Fatigue-aware greedy** (baseline, `fatigue_greedy_lineup`): like greedy, but at each event ranks swimmers by base time × (1 + the fatigue they'd carry into that race from its own earlier picks), using the same meet clock and fatigue rule as the simulator. Still one step at a time: it never holds a swimmer back for a later event. With fatigue 0 it reproduces greedy.
- Simulator: given a fixed lineup, sample all times, score each event's simulated races at once with `score_race_batch`, sum Stanford's points; average over 1,000 runs.
- **Rollout policy** (`rollout.py`): state = current event + each swimmer's races so far (which sets their remaining events and their fatigue). At event k, for every legal pair a (45–91 pairs): fill in events k+1.. with greedy (respecting the event limits), compute fatigue for the whole lineup, and estimate Q(s, a) = E[Stanford points at event k + points in the rest of the meet] over 200 simulated meets. Pick the pair with the highest Q. Events before k don't depend on a, so they're left out of Q. Every action at every event uses the same draws (common random numbers).
- **MCTS policy** (`mcts.py`): same state and actions, but only pairs from the 6 fastest eligible swimmers (by base time): up to 15 pairs per event. At each event, run N iterations from that event:
  1. Selection: UCB1, V(child) + c·√(ln N(parent) / N(child)), with c = √2 and V rescaled to [0, 1] by the lowest and highest values seen in this search; unvisited actions first.
  2. Expansion: one new child (pair) per iteration.
  3. Rollout: finish the lineup with greedy; value = expected Stanford points from the root event to the end, from the same fatigue-aware expected-points table as rollout (200 draws, cached).
  4. Backpropagation along the path.
  - Then take the most-visited pair at the root, lock it in, and re-plan from a fresh tree at the next event.
  - **Backup = max by default:** V is the best value found below the child, not the average. Leaf values are deterministic expected points, so an action is as good as its best continuation, while averaging drags good actions down with every poor continuation explored below them. With the standard mean backup, MCTS fell short of rollout at the Wild Card even with 10,000 iterations (planning value 125.7 vs 127.7), and no c in {√2, 0.5, 0.2, 0.1, 0.05} fixed it at every meet. With max it matches rollout at every meet from 100–1,000 iterations, for every c tested. c was chosen using planning values only, not the evaluation draws.
- Keep building the lineup (policy) and scoring it (simulator) as separate steps.

## Full model (relays, Super Skins, Skins response, substitutions): current
The planner no longer uses the actual Skins stroke or the coaches' relay / Skins choices (`full_model.py`). The earlier v1 model (below) is kept for comparison.
- **Meet structure.**
  - Night before (open-loop plan): the 12 individual events, the 4x50 Free Relay A and B (legs in order), Super Skins A and B (back / breast / fly / free).
  - The men's 4x50 Free Relay is simulated, and the winner picks the Skins stroke. If an opponent wins, the stroke is random (stroke model). If Stanford wins, it picks the stroke with the highest value of its best response.
  - Closed-loop response once the stroke is known: 2 Skins entrants plus up to 2 strategic substitutions.
- **MDP:** 14 decisions in meet order: 200 Back, 200 Breast, 500 Free, **free relay**, 200 Fly … 200 Free, **Super Skins**. Relays interact with individual events through fatigue only (the relay limit never binds).
  - Free relay actions: the fastest 8 by 50 Free split 1–4 / 5–8, plus the 16 variants that swap one of them for the 9th or 10th fastest (17 candidates). Fixed leg order: second fastest leads off, fastest anchors.
  - Super Skins actions: legs from the 3 fastest per stroke, 8 different swimmers, the faster relay is A; the best 20 by total time.
  - Greedy completion: greedy individual events, the fastest-8 free relay, the fastest Super Skins.
- **Leaf value (exact expectation, no sampled chance node):** E[points before Skins, incl. the free relay] + Σ_team P(team wins relay) · Σ_s P(s | team) · V(s) + P(Stanford wins) · max_s V(s).
  - V(s) = expected points from Skins to the end (Skins, the 5 later individual events, Super Skins) with the best response to stroke s.
  - Because all plan decisions are committed before the stroke is known, the chance node sits below the plan in every leaf. It is enumerated (4 strokes), and its responses are cached by (stroke, plan, fatigue state).
  - The relay's noise is independent of the later events', so this equals the simulated expectation.
- **Best response:** every pair from the 4 fastest by fatigue-adjusted 50 in the stroke.
  - The 2 best pairs then get up to 2 greedy substitutions.
  - Candidate subs: a Skins entrant's later individual event, given to one of the 4 fastest (fatigue-adjusted) teammates with room under the 3-event limit; or a Skins entrant's Super Skins leg, given to one of the 3 fastest teammates in that stroke who isn't on a Super Skins relay.
- **Fatigue:** everything Stanford swims is on the meet clock: individual events, the relay legs it chose, Skins rounds, Super Skins rounds.
  - Inside Skins / Super Skins, round r carries rounds 1..r−1 (exact).
  - For later events, a Skins entrant is tired by the rounds they are expected to reach (still in the race in ≥ 50% of the draws).
  - Cache keys round fatigue to 3 decimals (0.1% of a time).
- **Stroke model (`skins_strokes.py`):**
  - Each swimmer's 50 per stroke, from CSL results only: CSL 50 Free; CSL 100 of the stroke × Stanford's fitted 50/100 ratio (also applied to women); CSL Skins times in that stroke from other meets. The fastest of these is used.
  - Team strength per stroke = its expected Skins points when every team enters its 2 best (2,000-draw simulation).
  - P(stroke | team) = softmax(strength / T). T fitted by maximum likelihood on the 16 real choices (chooser = actual relay winner): **T = 15** (log-likelihood −17.9 vs −22.2 for a uniform choice).
  - The predicted top stroke (argmax, independent of T) matches **8 of 16** real choices: 6 of 8 men's, 2 of 8 women's. Women's estimates are weaker (men's ratios, fewer data). Sensitivity: T = 0 (always the strongest) and T = 50.
  - Stanford's meets: Match #3 opponents favour free (Auburn 0.60), back (California 0.47), even (Ohio State). Match #5: free (NC State 0.59), breast (California 0.57), back (Indiana 0.71). Wild Card: back (Indiana 0.79), breast (California 0.58), fly (Louisville 0.54).
- **Opponents:** fixed to what they actually swam (individual events, both relays, Super Skins, actual times + 1% noise).
  - Their Skins entrants: the actual ones (actual round times) for the actual stroke.
  - **Counterfactual assumption:** for the other strokes, each team's 2 best by estimated 50, at that time × the typical round-to-round slowdown + noise.
  - This still lets the actual stroke enter through the opponents' entrants (as specified): their real times vs our estimates for the others.
- **Evaluation:** the same 5,000 fresh draws per meet, scored (a) on the actual stroke, (b) averaged over the stroke model (relay winner simulated per draw).
  - Responses are chosen on the planning draws (200).
  - "Coaches" uses the actual individual events, relays (round-1 Super Skins legs) and Skins entrants for the actual stroke. For other strokes, their 2 fastest by base 50. No subs.

**Current results (calibrated simulator + 100 IM rule; `full_model_report.py`, fitted T):**

| Meet (real men's total) | 1 Coaches | 2 Coaches + best response | 3 Old MCTS (indiv. only) | Greedy (full) | Rollout (full) | 4 MCTS (full) |
|---|---|---|---|---|---|---|
| Match #3 (254), actual stroke / stroke model | 324.1 / 342.6 | 324.1 / 345.5 | 337.6 / 356.4 | 339.0 / 358.2 | 338.6 / 362.3 | 335.5 / 366.1 |
| Match #5 (170) | 186.2 / 184.8 | 210.4 / 199.3 | 195.9 / 195.2 | 260.4 / 255.9 | 270.6 / 264.7 | 270.8 / 265.0 |
| Wild Card (223.5) | 267.5 / 261.2 | 285.6 / 270.5 | 290.8 / 281.4 | 327.1 / 317.8 | 331.1 / 321.7 | 331.3 / 321.7 |

- Gains (actual stroke / stroke model):

  | Gain | Match #3 | Match #5 | Wild Card |
  |---|---|---|---|
  | 2 − 1 (reacting alone) | +0.0 / +2.9 | +24.2 / +14.5 | +18.1 / +9.4 |
  | 4 − 3 (planning relays + response) | −2.1 / +9.7 | +74.9 / +69.8 | +40.5 / +40.3 |
  | 4 − 1 | +11.4 / +23.5 | +84.6 / +80.3 | +63.8 / +60.5 |

- Temperature barely matters (T = 0 / 50 change the gains by ≤ 2.5). MCTS now takes 17–24 min per meet (rollout 3–5 min): the 20-min half-life gives many more distinct fatigue states, so far fewer cache hits.
- Match #3: MCTS plans for the stroke model (+7.9 over greedy there) at the cost of the actual stroke (breast; −3.5 vs greedy), MCTS vs greedy: 100 IM Holmes for Harrington, 100 Fly Holmes for Stanislaus, Li for McFadden on free relay B, and Super Skins A Wiener – Li – Harrington – Tan (greedy: Ekk – Ntoumas – Kiær Sørensen – Harrington), which keeps Harrington free for back/free Skins.
- Totals rose 12–18 points per lineup vs before calibration (less fatigue at 1.5% / 20 min than 3% / 10 min for typical gaps); the model's edge over the coaches is a little smaller at Match #3 and the Wild Card (4 − 1: +15.1 → +11.4, +72.6 → +63.8) and about the same at Match #5.

Before calibration (3% / 10 min, 1% noise, old 100 IM rule):

| Meet (real men's total) | 1 Coaches | 2 Coaches + best response | 3 Old MCTS (indiv. only) | Greedy (full) | Rollout (full) | 4 MCTS (full) |
|---|---|---|---|---|---|---|
| Match #3 (254), actual stroke / stroke model | 306.2 / 323.8 | 306.2 / 327.6 | 318.5 / 342.5 | 321.2 / 345.5 | 321.3 / 348.1 | 321.3 / 348.1 |
| Match #5 (170) | 170.7 / 170.1 | 191.3 / 178.8 | 179.2 / 179.2 | 245.6 / 240.6 | 258.2 / 249.1 | 257.8 / 250.1 |
| Wild Card (223.5) | 254.1 / 244.3 | 272.1 / 251.8 | 281.9 / 267.0 | 319.9 / 307.5 | 326.9 / 313.2 | 326.7 / 313.8 |

- Gains then (actual stroke / stroke model): 2 − 1 +0.0 / +3.7, +20.6 / +8.7, +18.0 / +7.5; 4 − 3 +2.8 / +5.6, +78.6 / +70.8, +44.8 / +46.9; 4 − 1 +15.1 / +24.3, +87.1 / +80.0, +72.6 / +69.6. Paired SEs below 1 point. MCTS (4–6 min per meet then) was +0.0 / +1.0 / +0.6 over rollout under the stroke model.
- The Super Skins decomposition and robustness numbers below are from before calibration.

### Simulator calibration (current)
Goal: make the simulated meets as realistic as the data allows, with each parameter fitted to data rather than tuned to match the three real totals.
- **Fatigue:** joint grid over half-life (10–45 min), per-100 fatigue and distance exponent on the 1,238 repeat CSL swims (all teams, relay/Skins 50s on the clock). Best: **20 min, 1.5% per 100, exponent 0.5** (SSE 505.5 vs 512.5 at 10 min / 3.1%). The 50's load is flat from 0.6 to 1.0, so the distance rule's 0.71 stays. Also matches Skins round-to-round slowdowns better (predicted ~0.9 / 1.8 / 2.5% vs real 1–2%; the 10-min model said 1.7 / 3.0 / 4.0%).
- **Stanford noise:** sd of log(actual / predicted) on the 72 entries = 1.8%, so 1% was too small. Random-effects split: **0.9% swimmer-day** (shared by a swimmer's swims in a meet: individual, relay legs, Skins, Super Skins; ICC 0.27, p = 0.07) **× 1.5% per swim**. Meet-wide shared part ~0.3% (ignored).
- **Opponent noise:** same swimmer, same event, different CSL meets: 0.9% (men 1.0%) → 1.0% kept for times actually swum; estimated counterfactual Skins entrants get 1.5%.
- **Relays:** with the refitted exchange gain (0.97 s) Stanford's 9 completed round-1 relays are predicted with no bias, sd ~1.1% (the simulator gives ~0.9–1.0% for a relay).
- **Realism check (`meet_runthrough.py`, coaches' lineup, actual stroke and entrants, 45 event-meets):** real points inside the simulated 10–90% range for **71%** (old parameters 53%; ideal 80%); mean PIT 0.40 (ideal 0.5). Meet totals: Match #3 sim 324 (10–90% 290–357) vs real 254; Match #5 186 (148–223) vs 170; Wild Card 267 (224–308) vs 223.5.
  - The simulator still runs high (~+45 per meet on average). Known parts: three Stanford relays were DSQ'd in reality but are swum in simulation (Match #3 free relay sim 26.5 vs real 10; Wild Card free relay and Super Skins); Match #3 Super Skins (Stanford A lost all 4 rounds to California A, 84.99 vs 84.96 s in round 1); Match #3 individual 151 vs 129. Not tuned away: fitting parameters to three real totals would overfit.
  - Old vs new: old parameters 53% coverage, totals 324 / 189 / 276; new fatigue alone keeps coverage at 53%; new noise is what widens the distributions to realistic spread.
- **Where the gain comes from: Super Skins.**
  - Match #5: coaches' lineup + the model's Super Skins relays alone +57.9 (actual stroke). The model's A relay (Harland – Li – Harrington – Tan) is predicted at 83.8 s in round 1, vs the opponents' actual 85.0–86.2 s and the coaches' relays at 85.6 / 87.0 s. The elimination format turns a 1–2 s edge into winning every round (up to 4 × 18 points per relay).
  - Wild Card +27.7 from Super Skins, the rest from individual events and the free relay. The model's free relay wins 35–40% of the time vs 4% for the coaches'.
  - Match #3: small gains (the coaches' relays were already near the model's best).
- **Robustness to slow predictions:** with all of Stanford's times 1% / 2% slower (systematic, everyone), greedy (full) − coaches on the actual stroke is +15.6 / +14.7 (Match #3), +53.1 / +30.1 (Match #5), +76.1 / +59.6 (Wild Card). Absolute totals fall a lot (coaches 306 → 238 → 168 at Match #3), so the totals are very sensitive to the prediction level, but the model's edge over the coaches survives.
- **Responses (fitted T, full MCTS plans; full list in `full_model_plans.md`):** Skins entrants are the obvious specialists, Li & Ntoumas (breast), Harrington & Tan or Kravchenko (free), Harrington & Ekk / Harland (back), Tan & Holmes (fly), and subs move a later swim off a Skins entrant. Examples:
  - Wild Card, if free: Skins Tan & Kravchenko, sub Kiær Sørensen for Tan in the 100 Fly. If breast: Mueller for Ntoumas in the 100 Breast.
  - Match #5, if breast: Carvalho for Li in the 200 IM.
  - With the coaches' lineup the subs matter more (e.g. Match #5, if back: Wiener for Carvalho in the 200 IM and Tan for Harrington on Super Skins fly).
- **Caveats:**
  - The rules for substitutions and submitted lineups are assumed (see CSL rules).
  - Stanford's 50s are predictions (many 50 Back/Breast/Fly from 100s) while opponents' relay and Super Skins times are actual, so a systematic Stanford prediction bias moves Super Skins a lot.
  - The real Stanford Super Skins totals were 82 / 56 / 88; the model's plans score far more, which can't be checked against real meets.
  - Opponents don't react (fixed lineups, no subs).
  - Skins rounds' fatigue on later events uses expected rounds, not per draw.

## Results so far, v1 (individual events planned; relays and Skins = coaches' actual entrants)
These v1 tables and the fatigue sweeps were computed before the calibration (3% per 100, half-life 10 min, 1% noise, old 100 IM rule); rerunning the scripts now uses the calibrated settings.
Evaluated by `fixed_swims_report.py` on the same 5,000 fresh simulated meets (3% fatigue per 100 × (distance/100)^0.5, half-life 10 min); each policy re-plans under each setting. "Individual only" = individual points, no relay/Skins fatigue. The other columns add the 4x50 Free Relay, Skins and Super Skins points, with a 50 counting as 0.71 (distance rule, default) / 1.0 / 0.38 of a 100's fatigue.

| Meet (real men's total) | Lineup | Individual only | 50 = 0.71 (default) | 50 = 1.0 | 50 = 0.38 |
|---|---|---|---|---|---|
| Match #3 (254) | Coaches | 149.5 | 309.3 | 284.4 | 328.3 |
| | Greedy | 166.0 | 322.0 | 296.7 | 341.7 |
| | Fatigue-aware greedy | 166.1 | 321.6 | 296.4 | 341.5 |
| | Rollout | 166.2 | 322.0 | 296.7 | 341.6 |
| | MCTS 1,000 | 166.2 | 322.0 | 296.7 | 341.6 |
| Match #5 (170) | Coaches | 104.6 | 176.6 | 166.0 | 194.9 |
| | Greedy | 114.9 | 185.1 | 173.7 | 204.3 |
| | Fatigue-aware greedy | 116.6 | 180.0 | 167.8 | 199.3 |
| | Rollout | 116.6 | 185.6 | 174.3 | 205.3 |
| | MCTS 1,000 | 116.6 | 186.2 | 174.7 | 205.7 |
| Wild Card (223.5) | Coaches | 99.5 | 263.2 | 245.8 | 283.5 |
| | Greedy | 123.3 | 286.5 | 270.9 | 305.3 |
| | Fatigue-aware greedy | 124.7 | 288.5 | 273.0 | 307.3 |
| | Rollout | 126.0 | 289.0 | 273.5 | 306.7 |
| | MCTS 1,000 | 126.0 | 289.7 | 274.0 | 310.3 |

- MCTS − coaches: individual only +16.7 / +12.0 / +26.6; default +12.6 / +9.7 / +26.5 (1.0: +12.3 / +8.7 / +28.2; 0.38: +13.3 / +10.7 / +26.8).
- Distance scaling of individual races alone changes little (50 = 1.0 column vs before: coaches 283.2 / 166.3 / 245.8 → 284.4 / 166.0 / 245.8; MCTS − coaches +13.6 / +9.8 / +30.1 → +12.3 / +8.7 / +28.2): the 500 and 200s tire more, the 50 Free less. The big change is the default 50 load (1.0 → 0.71), which raises Skins and Super Skins points by 10–25 per meet.
- Relay / Skins / Super Skins points barely depend on the lineup (coaches vs MCTS within about 4 points per event), because the entrants are fixed and the lineup only changes their fatigue. Exception: fatigue-aware greedy at Match #5 puts Tan in the 100 Free 15 min before Skins; he starts Skins tired, sits on the round-1 cut, and Stanford loses Skins points (−5.0 total vs greedy at 3%). It can't see relay/Skins points; rollout and MCTS can.
- Coaches' lineup vs real (relay / Skins / Super Skins), default: Match #3 25.3 / 30.8 / 108.9 (real 10 / 33 / 82), Match #5 9.9 / 34.5 / 31.0 (12 / 20 / 56), Wild Card 15.3 / 41.5 / 110.6 (10 / 26 / 88). Totals 165 / 75 / 167 vs real 125 / 88 / 124 (at 1.0: 143 / 66 / 151). The relay is too high partly because two real Stanford relays were DSQ'd. Single real meets are noisy checks.
- Before distance scaling (every race = 1 unit, 50 = 1.0): coaches 283.2 / 166.3 / 245.8, MCTS 296.8 / 176.1 / 275.9.
- With relay/Skins points, rollout is occasionally slightly below greedy (Match #3 at 3%: −0.1): the Skins/Super Skins points are estimated on only 200 planning draws.

### Individual points only, with relay/Skins as fixed fatigue (Stage 1)
Fixed relay/Skins swims counted as 0 (previous model) / 1.0 / 0.5 of a race (individual points only):

| Meet | Coaches | Greedy | Fatigue-aware greedy | Rollout | MCTS 1,000 |
|---|---|---|---|---|---|
| Match #3 | 149.9 / **142.3** / 146.4 | 167.2 / **156.5** / 162.0 | 168.1 / **157.5** / 163.0 | 168.1 / **158.1** / 162.9 | 168.1 / **158.1** / 162.9 |
| Match #5 | 105.2 / **100.5** / 102.8 | 116.0 / **108.6** / 112.3 | 118.1 / **110.9** / 114.5 | 118.1 / **109.7** / 112.8 | 118.1 / **110.9** / 114.5 |
| Wild Card | 99.6 / **94.6** / 97.0 | 124.1 / **119.6** / 121.8 | 125.7 / **121.8** / 123.7 | 127.6 / **122.0** / 125.4 | 127.6 / **123.5** / 125.4 |

- Every lineup loses points: the coaches 4.7–7.6, greedy 4.5–10.7, MCTS 4.1–10.0.
- Greedy's lead over the coaches shrinks at Match #3 (+17.3 → +14.3) and Match #5 (+10.9 → +8.1) but not at the Wild Card (+24.6 → +25.0). MCTS's lead: +18.2 → +15.8, +13.0 → +10.5, +28.1 → +28.9.
- Do the planners avoid tiring the relay/Skins swimmers? Partly. Their main change is the 100 IM (14 min after the relay): rollout and MCTS replace relay swimmer Wiener or Harrington with Ntoumas (Match #3; rollout also at Match #5 and the Wild Card), and at the Wild Card both swap Carvalho (Skins round 1) out of the 200 IM for Holmes. They keep relay swimmer McFadden in the 200 Fly 6 min after his leg (+1.9%) and Skins swimmer Li in the 100 Breast after 4 Skins rounds (+3.5%), because they are still the best options there. The coaches avoided the first (Holmes/Stanislaus in the 200 Fly at Match #3 and #5), so total fixed-swim fatigue on individual races is similar: e.g. Match #5 coaches +4.6%, rollout +5.4%, MCTS +6.6%.
- The relay and Skins entrants are the coaches' choices, fitted to the coaches' own lineup, so this comparison slightly favours the coaches. Stage 2 (choosing relay legs) removes that.
- Rollout's one-step weakness shows again at Match #5 (109.7 vs MCTS 110.9): its 100 IM swap to Ntoumas looked better with a greedy finish but wasn't.

### Before fixed relay/Skins swims (individual events only)
Evaluated by `mcts.py` on 5,000 fresh simulated meets, the same draws for every lineup (fatigue 3% per race; run with `FIFTY_FATIGUE_FRACTION = 0` and `rollout.SCORE_RELAYS_SKINS = False` to reproduce):

| Meet | Real result | Actual lineup | Greedy | Fatigue-aware greedy | Rollout | MCTS 100 | MCTS 1,000 | MCTS 10,000 | MCTS 10,000 (mean backup) |
|---|---|---|---|---|---|---|---|---|---|
| Match #3 | 129.0 | 149.9 | 167.2 | 168.1 | 168.1 | 168.1 | 168.1 | 168.1 | 168.1 |
| Match #5 | 82.0 | 105.2 | 116.0 | 118.1 | 118.1 | 118.1 | 118.1 | 118.1 | 118.1 |
| Wild Card | 99.5 | 99.6 | 124.1 | 125.7 | 127.6 | 127.4 | 127.6 | 127.6 | 125.5 |

- MCTS time per meet (12 searches): about 0.3 s at 100 iterations, 1.2 s at 1,000, 8 s at 10,000.
- At the fitted 3%, MCTS (max backup) finds the same lineups as rollout from 1,000 iterations; with 100 it is 0.2 short at the Wild Card. Standard mean-backup UCT falls 2.1 short at the Wild Card even with 10,000 iterations.
- MCTS beats rollout where rollout's one-step lookahead fails (see the fatigue sweep below).

- Rollout beats greedy at every meet (standard error of the gap ≤ 0.1 thanks to the shared draws). Its changes avoid back-to-back swims and move swimmers to events where an extra point is easier: e.g. Match #3 100 Fly Holmes instead of Tan; Wild Card 100 Free Kiær Sørensen, 200 IM Carvalho, 50 Free Kravchenko. The gain is small because rollout looks only one step ahead and finishes with a fatigue-unaware greedy.
- Before fatigue, greedy scored 176.3 / 124.5 / 132.6 (1,000 runs).
- **Fatigue sweep with distance scaling (current; `fatigue_sweep.py`, figures `fig_fatigue_*`; x-axis = fatigue per 100, 50 = 0.71):**
  - Coaches 339.9 → 309.3 (3%) → 267.2 (5%), 212.9 → 176.6 → 158.9, 299.1 → 263.2 → 231.4. Greedy 365.1 → 322.0 → 274.0, 230.9 → 185.1 → 161.9, 331.9 → 286.5 → 253.7.
  - MCTS − greedy at 3%: +0.0 / +1.2 / +3.2; at 5%: +1.8 / +4.2 / +9.5. Rollout +0.0 / +0.5 / +2.5 at 3%, +2.4 / +3.3 / +6.6 at 5%.
  - MCTS is no longer always ≥ rollout: 0.2–0.7 below it at 7 of 63 (meet, level) runs, all at 3.5–5% (top-6 action limit and 200 planning draws).
  - Fatigue-aware greedy: −5.0 / −10.9 vs greedy at Match #5 (3% / 5%), collapses at the Wild Card above 4.25%.
- **Fatigue sweep, totals incl. relay/Skins points (before distance scaling; 50 = 1.0):**
  - Every lineup loses a lot more: coaches 339.9 → 236.3, 212.9 → 148.5, 299.1 → 215.6 from 0% to 5%, because Super Skins and Skins are swum late by swimmers who are tired from the whole meet (and from earlier rounds).
  - Greedy 365.1 → 244.6, 230.9 → 151.3, 331.9 → 238.4. MCTS − greedy at 3%: +0.3 / +1.5 / +4.4; at 5%: +2.7 / +4.9 / +8.0. Rollout +2.1 / +4.7 / +7.6 at 5%.
  - Fatigue-aware greedy now falls apart at Match #5 (−5.3 vs greedy at 3%, −9.7 at 5%) by tiring Skins swimmer Tan; it is fine at Match #3 and the Wild Card.
  - MCTS − coaches at 3%: +13.6 / +9.8 / +30.1; at 5%: +11.0 / +7.7 / +30.9.
- **Fatigue sweep, individual points only, with fixed relay/Skins fatigue (Stage 1):**
  - Coaches lost 9–14 points from 0% to 5% (150.9 → 137.0, 106.4 → 96.9, 100.1 → 91.1): their relay and Skins swimmers carry fatigue into the 100 IM, 100 Free and 100 Breast.
  - Greedy lost 21–30 (176.2 → 146.2, 124.4 → 99.7, 132.9 → 111.9).
  - Gain over greedy at 3%: rollout +1.5 / +1.0 / +2.5, MCTS +1.5 / +2.3 / +4.0, fatigue-aware greedy +0.9 / +2.3 / +2.3. At 5%: rollout +3.2 / +5.1 / +6.9, MCTS +4.3 / +5.5 / +7.3, fatigue-aware greedy +3.0 / +2.8 / +1.2.
  - MCTS was never worse than rollout; rollout's dips were at 2.5–3.25%. Fatigue-aware greedy collapsed at the Wild Card above 3%.
  - MCTS beats the coaches by 15.8 / 10.4 / 28.9 at 3% and 13.5 / 8.3 / 28.0 at 5% (vs 18.2 / 12.9 / 28.0 and 16.4 / 11.2 / 27.1 before): the gap shrinks a little at Match #3 and #5, not at the Wild Card.
- **Fatigue sweep before fixed swims** (individual events only):
  - Coaches' lineup: loses only 0.9–2.0 points from 0% to 5%, because they rarely swim anyone back to back.
  - Greedy: loses about 2.7 points per 1% of fatigue (13–14 points at 5%): 176.2 → 162.3, 124.4 → 111.1, 132.9 → 119.0.
  - Rollout: equals greedy at 0% (greedy is already near-optimal for these predictions with no fatigue). Its edge grows with fatigue: +0.9 / +2.1 / +3.5 at the fitted 3%, +1.6 / +2.5 / +5.8 at 5%.
  - The edge is not monotonic: it drops at 3.5% (Match #3), 4% (Match #5) and 3.75% (Wild Card). That's one-step rollout's limitation, not noise. Its Q assumes greedy finishes the lineup, so at some levels it switches an early pick to one that looks better with a greedy finish but is worse with rollout's own later picks. E.g. at Match #5, 4%: the lineup rollout chose at 3.75% scores 116.9 at 4%, but rollout picks a 114.6 lineup (same result with 1,000 draws per action). So rollout leaves points on the table: the motivation for MCTS / repeated rollout.
  - **MCTS (1,000 iterations) fixes this.** It is never worse than rollout at any level and matches it up to 3.25–3.5%. Above that its gain keeps rising smoothly where rollout's drops: at 5%, MCTS +3.3 / +4.4 / +7.3 vs rollout +1.6 / +2.5 / +5.8 over greedy. At Match #5, 4% it finds exactly the 116.9 lineup rollout missed.
  - **Fatigue-aware greedy** recovers most of the planners' gain at Match #3 and #5 (equal to MCTS at most levels, occasionally 0.2 better, e.g. Match #5 at 1–2%, because MCTS plans on 200 draws, only considers the top 6, and finishes with plain greedy). But at the Wild Card it falls apart above about 3.25%: −1.0 vs plain greedy at 3.5%, while MCTS is +4.5. Avoiding tired stars one event at a time spends rested swimmers' 3-event limits early and leaves weaker options later; only lookahead avoids that. At Match #5 it also drops at 5% (+2.8 vs MCTS +4.4).
  - Rollout still beats the coaches by 9–33 points at every level, so fatigue alone doesn't explain the gap between the model and the coaches. The gap comes from the time predictions (and from relays/Skins, which the coaches must plan around).

- Simulated actual lineups run 0–23 points above real results. Per-swim errors of about 1.7% move meet totals by tens of points in close CSL races, so comparing one meet's simulated total with its real total is a weak check.
- Known misses (fixed by the 100 IM rule): Harrington's and Kiær Sørensen's 100 IM (no recent IM in any pool, predicted about 10% slow from old 200 IMs; now +1.0% / +2.8%).
- History: the v0 model (most recent SCY time, one greedy lineup for all meets) gave greedy 142.6 / 108.5 / 114.8 vs actual 120.5 / 88.0 / 89.8.

## How we got to v1 (for the write-up)
Each step was checked against Stanford's actual CSL swims. The prediction rules below were scored on the coaches' 69–72 actual entries (median |error|, mean bias, entries >4% off).
1. **v0 problems found:** one greedy lineup for all three meets drawn from the whole roster; times from any year since 2019 (including pre-college taper meets); the actual-lineup baseline fell back to the time swum at that meet (leakage).
2. **Drop taper meets** (`meet_labels.csv`): 43% of the roster's SCY swims were taper. Greedy fell 6–7 points per meet; 79 swimmer-event times got slower (median 1.9%).
3. **Per-meet rosters + date cut-offs + taper + 2% fallback, applied to both lineups.** Exposed 10 actual-lineup entries with no SCY time (mostly international swimmers with only LCM/SCM times), simulated as DNS → actual lineup far below the real results.
4. **Course conversion.** Daniel's rule of thumb was 4 s per 50 m for free and 5 s for other strokes. The fitted gaps were 3.2–4.1 s per 50 m for free, 3.3–4.8 s fly, 4.2–5.5 s back/breast/IM. We used per-event ratios instead of fixed seconds because a ratio scales with the swimmer's time. Spot checks were within about 0.3–2 s of actual CSL swims.
5. **Cross-event prediction.** Filled the last gaps, but the predictions were 5–10% slow. The cause was stale source times (e.g. 2022 high-school 200 IMs), not the ratios.
6. **Staleness fix.** Rules tried, using a 12-month window and a flat 2% taper slowdown:

   | Rule | Median error | Mean bias | Entries >4% off |
   |---|---|---|---|
   | SCY first | 1.75% | +0.9% | 6 |
   | In-season (any date) first | 1.80% | +1.3% | 9 |
   | Most recent, any label | 1.68% | +0.9% | 5 |
   | Fastest adjusted in window | 1.08% | −0.9% | 1 |

   - "In-season first" failed because unrested summer LCM swims convert to slow yards times.
   - The rule we chose keeps in-season priority, but only for this season (since Sept 1, 2026), then falls back to the fastest time in the window.
   - With per-swimmer slowdowns, pooled over event pairs: median error 1.09%, bias −0.17%, 4 entries >4% off.
   - Season-by-season slowdowns (current): median error 1.24%, bias −0.10%, 3 entries >4% off.
7. **Noise level:** going from 1% to 2% barely changes the simulated totals; the meet-level gaps come from prediction error, not the noise level.
8. **Fatigue** (see Current model). Daniel's design: fatigue grows with each race, stacks on back-to-back races, and recovers with the time that passes, which depends on the length of the events in between. Size and recovery speed were fitted from the CSL results rather than guessed.
9. **Relays and Skins as fixed fatigue (Stage 1).** Stanford's actual 4x50 Free Relay legs and Skins rounds added to the fatigue clock for every lineup. Everyone loses 4–11 points at 3%; greedy's lead over the coaches shrinks by about 3 points at Match #3 and #5, not at the Wild Card. The planners mostly move relay swimmers out of the 100 IM.
10. **Relay and Skins points.** Scored the 4x50 Free Relay, Skins (elimination rounds) and Super Skins with the actual entrants, Stanford times from predicted 50s with fatigue, and a fitted relay exchange gain (0.89 s). Totals are now comparable to the real men's totals (simulated coaches 283 / 166 / 246 vs real 254 / 170 / 223.5 at 50 = 1.0). The Skins round-to-round slowdowns show a 50 is about 0.38 of a race's fatigue, not 1.0. NumPy vectorised jackpots and parallel sweeps keep run times manageable.
11. **Distance-scaled fatigue.** A race adds fatigue ∝ √(distance/100), fitted from repeat CSL swims with relay/Skins 50s on the clock; a fixed 50 now adds 0.71 of a 100 by default. Lineups and the planners' edge change little; totals rise via Skins/Super Skins.
12. **Full model.** Relays and Super Skins became decisions; the Skins stroke became random (stroke model fitted on the 16 real choices) with a closed-loop Skins / substitution response; the planner no longer sees the actual stroke or the coaches' relay / Skins choices. Super Skins dominates the gains.
13. **100 IM from the 50s and simulator calibration.** Old 100 IMs (age-group swims) replaced by a sum-of-50s estimate (3 → 1 entries >4% off). Fatigue refitted jointly (20 min, 1.5% per 100); Stanford noise set from the real prediction errors (1.5% per swim × 0.9% swimmer-day form), opponents 1%. Realism check: 71% of real event results inside the simulated 10–90% range (53% before). Run-throughs of the final lineups in `meet_runthrough.pdf`.
- Caveat: these rules were chosen using the same 72 swims we measure them on. The final evaluation should test them on data they weren't chosen with.
- In step 1 of the time rule, the fastest swim this season is used; "most recent this season" was not tested.

## Next steps (in order)
0. **Full model: done** (relays, Super Skins, stroke model, Skins response, subs). Open: check the substitution and lineup-submission rules in the rulebook and update `csl_rules.py`; validate Stanford's predicted 50s / Super Skins legs against real relay splits (the main driver of the full model's gains); opponents' counterfactual Skins entrants.
1. **Rollout, MCTS and fatigue-aware greedy: done** (see Current model). Possible improvements: fatigue-aware greedy as the completion policy inside rollout/MCTS; reuse the subtree between events; widen the action space beyond the top 6 at high fatigue.
2. **Decide the 50's fatigue load**: distance rule 0.71 (default, also the repeat-swim refit) vs 0.38 (Skins round-to-round slowdowns). Possibly refit the half-life with distance scaling (15–30 min fit slightly better). Possibly model relay DSQ risk.
3. **Relays and Skins, Stage 2:** make the 4x50 Free Relay legs (and later Super Skins) decisions: predict 50 splits per swimmer, add relay actions under the 2-relay limit, score relays with RELAY_POINTS, and let rollout/MCTS trade relay legs against individual events. Skins stays fixed (chosen live).
4. Women's events, sensitivity analysis (noise level, number of simulations, taper shrinkage k, 12-month window, fatigue half-life 10/15/20 min).
   - Fatigue from relays and Skins once those are modelled.
   - 100 IM from the 50s: done. Swimmer-day noise and calibrated fatigue: done.
   - Possible noise change: per-prediction noise (larger for cross-event and converted times).
5. Final evaluation: for each meet, predict only from other meets' data; optionally evaluate every team at every meet (32 cases). Use the same random draws (common random numbers) when comparing lineups, and fresh draws for evaluation. Then the write-up.

## Conventions
- Daniel prefers explanations without code unless he asks for code.
- Times in seconds (1:42.35 → 102.35). Event names match `csl_rules.py` ("100 Free", "200 Back", ...).
