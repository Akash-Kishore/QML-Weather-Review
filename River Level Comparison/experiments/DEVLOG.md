# Development log for experiments 2 and 3 (eight development rivers only)

Choices made while writing the code, before the new-river archive was opened. RULES-2-3.md is unchanged.

- **Training length, experiment 2: 1,500 steps for every model.** With 600 steps the 4-state quantum model was still improving
  (about 0.005 bits better at 1,500 steps on three rivers; 5-state classical about 0.001). Longer training avoids an unfair loss for quantum.
- **Calendar blocks.** Scored parts of the windows are fixed 9-day blocks shared by all rivers, so the ranges allow for floods hitting several rivers at once.
- **Short gaps.** Up to 3 missing hours are filled in a straight line. Windows with longer gaps are not used.
- **Experiment 3 forecaster.** Boosted trees, absolute-error loss, 100 rounds, half the inputs tried per split, 127 value bins
  (same error as 255 bins, faster). Training rows every 3 hours; every test hour is scored.
- **Generated rows.** 96-hour sequences containing at least one big rise. Each 3-hour symbol is replaced by a real 3-hour change with the same symbol.
- **Experiment 3 memories** use 600 steps; each of the 20 repeats uses its own random start.

Checks: check_models.py (models against direct calculation), check_scoring.py (labels, ranges, cleaning, windows),
check_exp3.py (generated rows; no look-ahead).

## Trial results (development rivers, not final evidence; full output in dev-runs)

- Experiment 2, 600 steps, 8 rivers: quantum better per memory state at 2 and 3 states (8/8 rivers), no clear difference at 4;
  worse at equal parameter count at every size; no clear difference from the simple history chain.
- Experiment 3, 8 rivers, 20 river-years: extra generated data made the forecaster worse for every generator, quantum included (3a hurts);
  correction from the quantum memory made no clear difference (3b). No design change was made after seeing this.

Code locked before the new rivers were opened: CODE-2-3.sha256.

## Final scoring, 23 December 2026

Experiments 2 and 3 were each scored once on the 40 new rivers with the locked code. No river or river-year failed. No rerun changed a result.
Checks afterwards: verify_exp2.py, verify_exp2_fit.py + verify_exp2_score.py, verify_exp3.py, verify_exp3_raw.py, and an exact rerun of 03098600 in 2022.

## Repeat of experiments 1 and 4 (development checks before the fresh rivers were chosen)

- Experiment 4: 500 against 1,500 steps on three rivers, unpenalised setting. Importance spread went from 0.034 to 0.037 (quantum), 0.030 to 0.023 (no entanglement),
  0.057 to 0.042 (network). Part of the quantum steadiness gain in the first run came from an under-trained network. The repeat uses 1,500 steps.
- Experiment 1: wider tuning ranges run on the six development rivers; chosen bandwidths now lie inside the range. All four labels: no clear difference.
- Tied scores are handled as in scikit-learn (checked inside the program for the first draw of every river and size).

## Repeat of experiment 1 on 40 fresh rivers, final scoring, 23 December 2026

Scored once with the locked code (CODE-1-4-FINAL.sha256): 160 of 160 parts, no failures. Labels: 50 cases hurts (borderline), 100 (main), 250 and 1,000 no clear difference.
Fifteen rivers have fewer than 500 warning cases before 2021, so their 1,000-case sets hold fewer than half positives, as the rules allow.
Checks: verify_exp1_raw.py (inputs rebuilt from the archive, identical), verify_exp1_score.py (gate-by-gate circuit, scikit-learn scores, separate table, 12 other resampling seeds),
verify_exp1_solver.py (the SVM solver's stopping tolerance can move a single fit by up to 0.008, but averages by at most 0.0002; with a strict tolerance the two circuit codes agree to 5e-7).
The 50-case label is "hurts" under 11 of 12 other resampling seeds; the other three labels never change.

Experiment 4: the scoring run was stopped once by me (195 of 480 parts done, all checked) and continued with 9 workers instead of 5 to finish sooner. No score had been printed.
verify_exp4_fit.py: separate gate-by-gate circuits, hand-written optimiser and importance code match the program to 5e-6 on six cases (30 steps).

## Repeat of experiment 4 on 40 fresh rivers, final scoring, 23 December 2026

480 of 480 parts, no failures, scored once with the locked code. Labels: importance spread (main) no clear difference; prediction spread hurts; R2 hurts.
Checks: verify_exp4_table.py (separate table from saved forecasts, other resampling seeds, same labels), verify_exp4_fit.py (separate circuits and optimiser),
verify_exp4_rerun.py (six jobs from before and after the restart rerun exactly: difference 0.0).

## Experiment 5 (cost), 23 December 2026

Rules RULES-5.md, code CODE-5.sha256, both locked before the 40 rivers were scored. All 360 models rebuilt; the 280 from experiment 2 match their saved scores within 7e-7 bits.
Main number: smallest budget labelled "helps" at 2 states without error = 1,000,000 runs per forecast (cost.txt). At equal stored numbers the quantum memory hurts at all three sizes.
Checks: check_circuits.py; verify_exp5_cirq.py (each gate and error applied by Cirq; agreement about 1e-16); verify_exp5_gates.py (480 memory gates need at most two two-qubit gates);
verify_exp5_table.py (own filter, own random draws, own ranges; all 84 labels identical, compare_labels.py).
Mistakes found and fixed before the code was locked: the Cirq check first left out the rotation between steps; one-qubit errors for 3 and 4 states were placed before that rotation instead of after the merged gate.
Qiskit Aer could not be used (its version does not fit the installed Qiskit); no package was changed.

## Experiment 6 (repeat of the memory gain on the 40 rivers of experiments 1 and 4), 23 December 2026

Rules RULES-6.md, code CODE-6.sha256. Before locking, the new code reproduced the saved experiment 2 scores of river 05410490 exactly (difference 0.0).

Parameter counts, noticed and measured after experiment 2 was scored and while experiment 6 was running (count_parameters.py, count_parameters.txt): the counts in the rules include parameters that change no probability.
Independent directions: quantum 2/3/4 states 21/51/93 (rules: 25/55/97); classical 2/3/4/5 states 13/29/51/79 (rules: 14/33/60/95). The comparisons named in the rules are unchanged; the paper reports both counts.

Experiment 6, final scoring: 840 of 840 models, no failures, scored once with the locked code (repeat.txt). The gain repeated: "helps" at 2, 3 and 4 states with the original, wide and narrow definitions. Similar parameters: hurts, hurts, no clear difference. Equal stored numbers: hurts at all three sizes.
Averaged over all 20 starts (secondary): helps at 2 and 3 states, no clear difference at 4.
Checks: verify_exp6.py (own cleaning, symbols, windows, filter, chain and ranges from the hourly levels: scores agree to 2e-11, 16 of 16 comparisons identical); verify_exp6_rerun.sh (two rivers, three definitions, 42 models fitted again: largest difference in any score 0).

## Check of units and time stamps, after all scoring, 23 December 2026

verify_units_time.py: two gauges of the earlier project are also in the archive. Their 3-hour changes agree exactly with the archive's metres at zero time shift (verify_units_time.txt).
At 05464500 the levels differ by a constant 1.5 ft, a different zero of the gauge; no result depends on it because these gauges are not among the 80 test rivers.

## Pilot files and two tables added to the paper, 23 December 2026, after all scoring

- The pilot of the memory models on the eight development rivers (before RULES-2-3.md was written) is now in the folder pilot. Experiments 2 and 4 followed from it; the paper says so.
- The noise test of RULES-2-3.md and the table of every setting of experiment 4 were in exp2.txt and exp4.txt but not in Online Resource 1. Both are now listed there (S4, S6). No score or label changed.
verify_averages.py (added while building the package): separate tables for the averages over 20 starts of experiment 6 and the 1,000-measurement row of experiment 1, from saved scores. verify_exp6.py and verify_exp1_score.py do not cover these seven rows.
