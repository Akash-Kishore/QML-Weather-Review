# Fixed rules for experiments 1 and 4

Written 23 December 2026, before either experiment was run. Event counts were looked at; no model result was.

Status: development tests. These rivers were used in earlier work, and experiment 4 follows a pilot on the same rivers.
Neither result is final until it is repeated on rivers never used before.

## Data
Hourly level of eight rivers, sampled every 3 hours. Six inputs, all from the river's own past: level now; change over 3, 12 and 24 hours;
past 72-hour maximum minus level now; past 72-hour mean. Inputs are converted to ranks using training years only.
Iowa rivers: test 2021-2025. Other rivers: test 2024-2025. Earlier years are for training (and, in experiment 4, validation).

## Experiment 1: does a quantum kernel help when few floods are labelled?
- Question asked of each model: the river is below its high-water level now; will it reach that level within 24 hours?
- High water = 95th percentile of the level in the first training period. This is not the official flood level.
- A river is included only with at least 5 separate events in the earlier years and 5 in the test years.
- Labelled cases: 50, 100, 250, 1,000. Half are positive, or all available positives if there are fewer. 20 random draws each.
- Main size: 100. The other sizes are secondary.
- Tuning uses only the labelled cases: 3 folds, grouped by 7-day block, scored by average precision.
- Quantum: 6-qubit kernel with pairwise entanglement, two repetitions. Bandwidth 0.3, 0.6, 1.2, 2.4; C 0.3, 3, 30.
- Controls: same kernel without entanglement (same grid); standard RBF kernel (gamma 0.05, 0.2, 0.8, 3.2; same C); logistic regression
  (C 0.1, 1, 10); boosted trees (3 or 7 leaves, 50 or 150 rounds). Untrained rules: level now; level now plus 8 times the last 3-hour rise.
- Main score: average precision on the test years (higher is better).
- 95% range: 2,000 resamples of rivers, label draws and 14-day test blocks together.
- Cost: repeat size 100 with 1,000 simulated measurements per kernel entry and count the circuit runs needed.

## Experiment 4: are quantum models steadier between training runs?
- Target: size of the largest rise in the next 24 hours (log scale). All eight rivers. 6,000 training rows, 20 random starts.
- Quantum: 6 qubits, 4 layers, ring entanglement, 79 parameters. Controls: same circuit without entanglement (79); tanh network (81).
- Every model gets four settings and the setting is chosen by mean validation error.
  Circuits: wide or near-zero start, penalty 0 or 0.003. Network: penalty 0, 0.001, 0.003, 0.01.
  The unpenalised network is also shown, because that is the comparison used in the published claim.
- Main score: spread in input importance = standard deviation over the 20 runs of each input's share of permutation importance, averaged over inputs.
- Secondary: spread in predictions divided by typical error; R2.
- 95% range: 2,000 resamples of rivers and runs together.

## Labels
- Helps: better than every control, 95% range excludes zero, and better on at least 5 of 6 rivers (experiment 1) or 6 of 8 (experiment 4).
  In experiment 4, R2 must also be no more than 0.01 below either control.
- Hurts: worse than at least one control by the same standard.
- No clear difference: anything else.
All sizes, settings and controls are reported.
