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
- Note: in 3 of 336 official races the margin exactly equalled the jackpot threshold and no jackpot was given; 3 other exact-threshold cases did get one. The code follows the rulebook (>=).

## Files
- `csl_rules.py`: rules as constants, plus `score_race(entries, table, threshold)`, `score_race_batch(teams, times, table, threshold)` (the same rules vectorised over many simulated races with NumPy; the self-check `python csl_rules.py` confirms it matches `score_race` exactly on about 48,000 random races with ties, jackpots and DNS) and `jackpot_threshold(event)`. Re-scoring all 336 real races from recorded times reproduces 333 of them (the 3 misses are the exact-threshold cases above). Do not change rules elsewhere; everything reads from here.
- `load_data.py`: loads data.
  - `build_times(df, course, exclude_labels)` → `times[swimmer][event]`, list of times in seconds, oldest first, one course. Drops taper-meet swims by default (`exclude_labels=("taper",)`).
  - `load_meet_labels()` → `{meet name: label}` from `meet_labels.csv`.
  - `csl[match][school][gender][swimmer][event]` → CSL times.
  - `lineups[match][school][gender][event]` → swimmers each team entered (Stanford excluded by default; pass `exclude=()` to include it).
  - Match keys: `csl_match_3`, `csl_match_5`, `csl_wild_card`, etc.
- `first_model.py`: run with `uv run python first_model.py` (a few seconds). Prints each meet's greedy vs actual lineup, any actual-lineup entries with no prior time, and the results table. If names print garbled on Windows, set `$env:PYTHONIOENCODING="utf-8"` first.
  - Constants: `MATCHES`, `MEET_DATES` (cut-offs), `SEASON_START`, `RECENT_WINDOW_DAYS`, `SLOWDOWN_SHRINK_K`, `FACTOR_FIT_CUTOFF`, `METERS_TO_YARDS_EVENT`, `EVENT_SOURCES`, `FATIGUE_PER_RACE`, `FATIGUE_HALF_LIFE_MIN`, `CHANGEOVER_MIN`, `SKINS_ROUND_GAP_MIN`.
  - Meet clock: `EVENT_START_MIN` (`event_start_minutes`); fatigue: `fatigue_penalties(lineup)`.
  - Fitted at import: `COURSE_FACTORS` (`fit_course_factors`), `TAPER_SLOWDOWNS` / `TEAM_TAPER_SLOWDOWN` (`fit_taper_slowdowns`), `EVENT_RATIOS` (`fit_event_ratios`).
  - `meet_roster(match)`, `converted_swims(df)`, `base_times(match)` → `{swimmer: {event: base time}}`.
  - `greedy_lineup(times)`, `fatigue_greedy_lineup(times, per_race)`, `actual_lineup(match)`, `opponent_entries(match)`, `simulate_meet(lineup, match, times)`.
- `rollout.py`: rollout policy. Run with `uv run python rollout.py` (a few seconds per meet). Prints the top-3 Q values per event, rollout vs greedy vs actual lineups, and the evaluation table.
  - `EventScorer(match, times, n_sims, seed)`: Stanford's points per event on a fixed set of draws (common random numbers), cached by (event, pair, fatigue penalties).
  - `rollout_lineup(match, times, n_sims=200)`, `evaluate(lineups, match, times)` (5,000 fresh draws, the same for every lineup, seed different from rollout's).
- `mcts.py`: MCTS policy. Run with `uv run python mcts.py` (about 1 min). Compares actual / greedy / rollout / MCTS at 100, 1,000 and 10,000 iterations (plus mean backup at 10,000) on 5,000 fresh draws, with timings and the events where each lineup differs from greedy.
  - `MCTSPlanner(match, times, n_sims=200, seed=0, per_race, top=6, c=√2, backup="max")`, `mcts_lineup(match, times, iterations=1000, ...)`.
- `fatigue_sweep.py`: per-race fatigue 0–5% in 0.25% steps (half-life fixed at 10 min). At each level fatigue-aware greedy, rollout and MCTS (1,000 iterations) are re-optimised; greedy and the actual lineup are fixed; all scored at that level on the same 5,000 fresh draws. Writes `fatigue_sweep.csv` and `fatigue_sweep_lineups.csv` (with `mcts` and `fatigue_greedy` columns). About 2.5 min.
- `plot_fatigue_sweep.py`: reads `fatigue_sweep.csv`, writes `fig_fatigue_points`, `fig_fatigue_loss`, `fig_fatigue_gain` (.png and .pdf for LaTeX). matplotlib was added to the project for this.
- `show_lineup_changes.py`: reads both sweep CSVs; writes `lineup_changes.md` (per meet, fatigue ranges where rollout keeps the same lineup and each event where it differs from greedy: who comes in for whom) and `fig_lineup_changes` (grid of events × fatigue levels, cells filled where rollout's pair differs from greedy's).
  - Pattern: at low fatigue rollout matches greedy or makes one swap. As fatigue rises it swaps more events, mostly breaking up back-to-back swims (e.g. Tan's 50 Free → 100 Fly, Harrington's 100 IM / 100 Free, Wiener's 100 IM → 100 Back → 200 IM) and handing those events to rested swimmers (Holmes, Kiær Sørensen, Kravchenko, Foucu, Ntoumas, Carvalho). At the fitted 3%: Match #3 1 swap, Match #5 2, Wild Card 3.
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
- Scope: men's individual events only. Relays and Skins excluded for now.
- Time prediction (`base_times(match)`), the same for greedy and the actual lineup. Only swims before the meet's cut-off. All courses are used:
  - **Course conversion:** LCM/SCM times are converted to yards with a per-event factor (SCY ≈ meters time × factor). The LCM factor is the median SCY/LCM ratio of each swimmer's best times in both courses in the same season and rest level (about 0.85 for back/breast/IM, 0.87 for sprint free/fly). There are too few SCM swims to fit per event, so SCM factor = LCM factor / 0.967 (SCM runs about 3.3% faster than LCM). 400/800/1500 m Free map to 500/1000/1650 yd Free; SCM 100 IM uses the 200 IM factor.
  - **Taper slowdown per swimmer, season by season:** taper swims are slowed by the swimmer's own percentage. Within one season and course, for each event: best taper time T, and best in-season time I from before that taper swim (the build-up to it); ratio I/T. Season value = median log ratio over that season's events. Swimmer value m_i = mean over their n_i seasons, shrunk toward the team median m with k = 1 pseudo-season: log(1+s_i) = (n_i·m_i + m)/(n_i + 1). Clipped at 0. Team median 2.0%; roster values 0.9% (Tan) to 3.4% (Carvalho).
  - **Which time:** (1) the fastest of this season's non-taper swims (since Sept 1, 2026); else (2) the fastest adjusted time (taper swims slowed) in the 12 months before the meet; else (3) the fastest adjusted time ever.
  - **Cross-event prediction:** if a CSL event still has no time, predict it from a related event (same stroke, neighbouring distance; IM from IM): related time × ratio. The ratio is the median target/source over swimmer-season pairs; use the related event with the smallest spread (robust std of the log ratio, 1.6–4.9%). No chaining.
  - All factors, ratios and slowdowns are fitted only on swims before Sept 1, 2026.
  - Accuracy on Stanford's 72 actual CSL entries: median error 1.24%, mean bias −0.10% (slightly fast), 3 entries off by >4%.
- **Fatigue** (`fatigue_penalties(lineup)`, applied to Stanford swimmers in `simulate_meet`; `fatigue=False` turns it off):
  - Meet clock (`EVENT_START_MIN`): all 30 events in order. Each lasts its typical race time (median CSL time × 1.05, so the last swimmer finishes) + 2 min changeover. Skins / Super Skins = 4 rounds with 3 min between rounds. The men's events start about 5–11 min apart, and the meet lasts about 2.5 h. So a 500 Free in between gives more rest than a 100 Breast.
  - Each swimmer has a fatigue level f (starts at 0). Before each race, f decays by 0.5^(minutes since their last race / half-life). The race's time penalty is f (time × (1 + f)). Then the race adds `FATIGUE_PER_RACE`. Back-to-back races stack.
  - Fitted on all 8 CSL meets (all teams, both genders). We used the 1,238 individual swims by swimmers who swam the same event at 2+ meets, comparing each swimmer only with themselves: log(time) = swimmer-event effect + per-race fatigue × penalty, with a grid over the half-life. Best fit: half-life 10 min, 3.0% per race (SE 1.1%). 15 min / 1.8% and 20 min / 1.2% fit almost as well; no recovery fits worse.
  - Only individual events count toward fatigue (relays/Skins aren't in the lineup yet). Opponents get no fatigue added, because their actual times already include it.
  - Barely changes the accuracy on the coaches' entries (bias −0.10% → −0.05%). Their entries have at most 0.56% penalty, because the coaches already spread swimmers out.
- Simulator noise: base time + Gaussian noise with standard deviation 1% of the time. No time = not eligible for greedy; an actual-lineup entry with no time is simulated as a DNS (none left after cross-event prediction).
- Opponents: fixed to the lineups they actually swam, given their actual times from that meet + the same 1% noise.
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

## Results so far (men's individual events, v1 + fatigue)
Evaluated by `mcts.py` on 5,000 fresh simulated meets, the same draws for every lineup (fatigue 3% per race):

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
- **Fatigue sweep** (`fatigue_sweep.py`, 0% → 5% per race; figures `fig_fatigue_*`):
  - Coaches' lineup: loses only 0.9–2.0 points from 0% to 5%, because they rarely swim anyone back to back.
  - Greedy: loses about 2.7 points per 1% of fatigue (13–14 points at 5%): 176.2 → 162.3, 124.4 → 111.1, 132.9 → 119.0.
  - Rollout: equals greedy at 0% (greedy is already near-optimal for these predictions with no fatigue). Its edge grows with fatigue: +0.9 / +2.1 / +3.5 at the fitted 3%, +1.6 / +2.5 / +5.8 at 5%.
  - The edge is not monotonic: it drops at 3.5% (Match #3), 4% (Match #5) and 3.75% (Wild Card). That's one-step rollout's limitation, not noise. Its Q assumes greedy finishes the lineup, so at some levels it switches an early pick to one that looks better with a greedy finish but is worse with rollout's own later picks. E.g. at Match #5, 4%: the lineup rollout chose at 3.75% scores 116.9 at 4%, but rollout picks a 114.6 lineup (same result with 1,000 draws per action). So rollout leaves points on the table: the motivation for MCTS / repeated rollout.
  - **MCTS (1,000 iterations) fixes this.** It is never worse than rollout at any level and matches it up to 3.25–3.5%. Above that its gain keeps rising smoothly where rollout's drops: at 5%, MCTS +3.3 / +4.4 / +7.3 vs rollout +1.6 / +2.5 / +5.8 over greedy. At Match #5, 4% it finds exactly the 116.9 lineup rollout missed.
  - **Fatigue-aware greedy** recovers most of the planners' gain at Match #3 and #5 (equal to MCTS at most levels, occasionally 0.2 better, e.g. Match #5 at 1–2%, because MCTS plans on 200 draws, only considers the top 6, and finishes with plain greedy). But at the Wild Card it falls apart above about 3.25%: −1.0 vs plain greedy at 3.5%, while MCTS is +4.5. Avoiding tired stars one event at a time spends rested swimmers' 3-event limits early and leaves weaker options later; only lookahead avoids that. At Match #5 it also drops at 5% (+2.8 vs MCTS +4.4).
  - Rollout still beats the coaches by 9–33 points at every level, so fatigue alone doesn't explain the gap between the model and the coaches. The gap comes from the time predictions (and from relays/Skins, which the coaches must plan around).

- Fatigue costs greedy 8–9 points per meet but the coaches' lineup only 0.6–1.5, because greedy ignores fatigue and stacks swimmers in back-to-back events. Greedy's lead shrinks to about 10–25 points under the same predictions; still partly an artifact (relays/Skins ignored).
- Simulated actual lineups run 0–23 points above real results. Per-swim errors of about 1.7% move meet totals by tens of points in close CSL races, so comparing one meet's simulated total with its real total is a weak check.
- Known misses: Harrington's and Kiær Sørensen's 100 IM (no recent IM in any pool, predicted about 10% slow from old 200 IMs).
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
- Caveat: these rules were chosen using the same 72 swims we measure them on. The final evaluation should test them on data they weren't chosen with.
- In step 1 of the time rule, the fastest swim this season is used; "most recent this season" was not tested.

## Next steps (in order)
1. **Rollout, MCTS and fatigue-aware greedy: done** (see Current model). Possible improvements: fatigue-aware greedy as the completion policy inside rollout/MCTS; reuse the subtree between events; widen the action space beyond the top 6 at high fatigue.
2. Women's events, sensitivity analysis (noise level, number of simulations, taper shrinkage k, 12-month window, fatigue half-life 10/15/20 min).
   - Fatigue from relays and Skins once those are modelled.
   - Possible fix for 100 IMs with no recent IM data: estimate the 100 IM from the swimmer's recent 50s of each stroke.
   - Possible noise change: per-prediction noise (larger for cross-event and converted times).
3. Final evaluation: for each meet, predict only from other meets' data; optionally evaluate every team at every meet (32 cases). Use the same random draws (common random numbers) when comparing lineups, and fresh draws for evaluation. Then the write-up.

## Conventions
- Daniel prefers explanations without code unless he asks for code.
- Times in seconds (1:42.35 → 102.35). Event names match `csl_rules.py` ("100 Free", "200 Back", ...).
