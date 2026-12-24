# Fixed rules for the repeat of experiments 1 and 4 on fresh rivers

Written 23 December 2026, before the fresh rivers were chosen. RULES.md (the first version) is unchanged; differences are listed here with reasons.
Data: the same verified archive as experiments 2 and 3.

## Rivers
- From the 3,184 gauges that passed the data rules in RULES-2-3.md, leaving out the 40 rivers of experiments 2 and 3.
- Shuffled with seed 20261224 and taken in order, at most 4 per two-digit prefix, until there are 40.
- A gauge is taken only with at least 5 separate high-water events in 2012-2020 and at least 5 in 2021-2024 (counted from levels, no model involved),
  and at least 60% of 3-hour rows usable in each period.
- High water = 95th percentile of the level in 2012-2018. This is not the official flood level.
- Inputs, targets and row spacing as in RULES.md, with gaps of up to 3 hours filled as in experiments 2 and 3.
- Training 2012-2018, validation 2019-2020, test 2021-2024. In experiment 1 the labelled cases come from 2012-2020.
- Code is finished on the development rivers first. The fresh rivers are scored once.

## Experiment 1: does a quantum kernel help when few floods are labelled?
As in RULES.md (sizes 50, 100, 250, 1,000; main size 100; 20 random draws; tuning inside the labelled cases; average precision), except:
- Wider tuning, because the first grid was too narrow for the quantum kernel.
  Both circuit kernels: bandwidth 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.6, 1.2. RBF: gamma 0.003, 0.01, 0.05, 0.2, 0.8, 3.2. C for all three: 0.3, 3, 30, 300.
  Logistic: C 0.01, 0.1, 1, 10, 100. Trees: 3 or 7 leaves, 50 or 150 rounds.
- Controls for the label: kernel without entanglement, RBF, logistic, trees, level now, level + trend.
- 95% range: 2,000 resamples of rivers, label draws and 14-day calendar blocks shared by all rivers.
- Cost: size 100 with 1,000 simulated measurements per kernel entry.

## Experiment 4: are quantum models steadier between training runs?
As in RULES.md (20 random starts, four settings per model chosen on validation years, same sizes of model), except:
- 1,500 training steps for every model instead of 500. On three development rivers every model still improved after 500 steps, the network most.
- The two secondary measures (spread in predictions, R2) get their own label by the same standard.

## Labels
- Helps: better than every control, 95% range excludes zero, better on at least 75% of rivers. In experiment 4, a "helps" on the main score also needs
  R2 no more than 0.01 below every control.
- Hurts: worse than at least one control by the same standard.
- No clear difference: anything else.
All sizes, settings and controls are reported.
