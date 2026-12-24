# Fixed rules for experiment 6: does the small-memory gain repeat, and does it depend on how steps are defined?

Written 23 December 2026, before any memory model was trained on these rivers.

Reason: the gain in experiment 2A is the only clear quantum gain in this project. It rests on one set of 40 rivers and one definition of the four symbols.

## Rivers
The 40 rivers of experiments 1 and 4 (seed 20261224). None is among the 40 rivers of experiments 2, 3 and 5. They were used for other questions,
but no memory model has been trained or scored on them. Levels are read again from the same verified archive.
Training 2012-2018, validation 2019-2020, test 2021-2024.

## 6A. Repeat with the original definition (main)
Everything as in experiment 2: symbols, windows, 1,500 steps, 20 starts, start chosen on validation years, score in bits per 3-hour step.
- 6A-1, main: quantum against classical memory with the same number of states (2, 3, 4). Main case: 2 states.
- 6A-2: similar number of parameters (25 against 33, 55 against 60, 97 against 95).
- 6A-3: best quantum memory against the chain of the last 1 to 5 steps.
- 6A-4: same stored numbers when simulated, as in rule 5D (quantum 2, 3, 4 against classical 4, 9, 16 states).
The gain counts as repeated only if the main case again gets the label "helps".

## 6B. Other definitions of the symbols
Same rivers, same-state comparisons only (2, 3, 4 states).
- Wide: steady means within 0.05 ft; a big rise is above the 90th percentile of training rises.
- Narrow: steady means within 0.01 ft; a big rise is above the 50th percentile of training rises.
Scores under different definitions are not compared with each other, only quantum against classical within one definition.

## Labels
As in experiment 2: 2,000 resamples of rivers and shared 9-day blocks; "helps" needs a 95% range that excludes zero and at least 75% of rivers.
A combined table for all 80 rivers is descriptive only. Every result is reported, whichever way it goes. The rivers are run once.
