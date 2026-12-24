# Fixed rules for experiments 2 and 3, on rivers never used before

Written 23 December 2026 while the archive was still downloading. No file inside it had been opened.
Data: CAMELSH hourly gauge records, Hourly2.zip, Zenodo record 16729675, CC BY 4.0, md5 8bab1c99329db3fa6b1b6cb464a2a573.

## Choosing the rivers
Only file names, dates, units, missing values and the checks below may be looked at when choosing.
1. The gauge has hourly water level and is not in excluded_gauges.txt (every gauge number found in the earlier project files).
2. At least 85% of hours present in 2012-2020, and at least 85% in 2021-2024.
3. The level moves: at least 5% of 3-hour steps change by more than 0.02 ft.
4. Not tidal or run on a daily cycle: correlation between the 3-hour change now and the one 12 or 24 hours earlier is below 0.5.
5. Eligible gauges are shuffled with seed 20261223. The first 40 are taken, with at most 4 per two-digit number prefix (a rough region).
   If fewer than 30 qualify, the 85% limit is lowered to 75% once and this is reported.
Levels are converted to feet. A one-hour jump above 10 ft that reverses within 3 hours is treated as missing.
Training 2012-2018, validation 2019-2020, test 2021-2024.
All code is finished on the eight development rivers first. The new rivers are then scored once. Any later rerun is reported as such.

## Experiment 2: does a small quantum memory track a river better?
- Each 3-hour step is a fall, steady (within 0.02 ft), a rise, or a big rise (above the 75th percentile of training rises).
- Score: bits per step for predicting the next symbol, on 96-step windows with the first 24 steps as warm-up. Lower is better.
- Quantum memory: 2, 3 and 4 states. Classical memory (hidden Markov model): 2, 3, 4 and 5 states.
- 20 random starts per model. The start is chosen by validation score. The average over starts is also reported.
- Classical models are trained by gradient and then by the standard EM method, so they are not under-trained.
- Removing quantum coherence turns this quantum model into the classical one, so the classical model is also the "no quantum effect" control.

Three questions, each with its own label:
- 2A, same memory size: quantum against classical with the same number of states. Main case: 2 states.
- 2B, same number of parameters: quantum 2, 3, 4 states (25, 55, 97) against classical 3, 4, 5 states (33, 60, 95).
- 2C, against simple history: best quantum model against a chain that remembers the last 1 to 5 steps, length chosen on validation years.
Noise: the quantum state is mixed with random noise of 1, 5, 10 and 20% per step, without retraining.

## Experiment 3: can quantum pre- or post-processing improve a classical forecaster as rivers change?
- Forecaster: boosted trees with the full 72-hour level history, predicting the highest rise in the next 24 hours.
- Each test year 2021-2024 is forecast by a model retrained on the three years before it. Nothing later is used.
- 3a, extra training data: a 3-state quantum memory, refitted on the same three years, generates river sequences. Those containing a big rise
  are turned into levels using real changes from the training years and added as 50% extra rows.
  Controls: no extra data; classical generator with 3 states; classical generator with 4 states; repeated real big-rise windows.
- 3b, correction: a small tree model corrects the forecast error using the 3-state quantum memory. It is fitted on the last training year,
  with forecasts from a model that did not see that year.
  Controls: no correction; correction from 3- and 4-state classical memory; correction from the last eight 3-hour changes.
- 20 repeats with different random starts.
- Main score: mean absolute error over all test hours, as a share of the "no change" error.
- Also reported: error in the hours with the largest 5% of rises (chosen by outcome, so not used for a label), change in error from year to year,
  and spread of forecasts between repeats. The last two measure stability.

## Labels
95% ranges: 2,000 resamples of rivers and time blocks together (9 days in experiment 2, 14 days in experiment 3).
- Helps: better than every control in that question, range excludes zero, and better on at least 75% of rivers.
- Hurts: worse than at least one control by the same standard.
- No clear difference: anything else.
Every size, control and river is reported, including failures. "Helps" in 2A means a gain per memory state only, not a better forecast.
