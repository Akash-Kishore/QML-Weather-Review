# Reproduce the offline learning study

Extract the bundle with its project directories left as siblings. The new code is in `Offline Flood Learning`. The earlier projects supply the pinned USGS inputs, the trained reference, the exact circuit and the verified flood replay. No external network, QPU or GPU is required for execution. Use Python 3.13.18 with the environment listed in `results/run_record.json` and the prior replay's `REPRODUCE.md`. Load serialized model files only from a trusted bundle.

From the `Offline Flood Learning` directory, use the following commands. Run and repeat write to new directories. The exact control writes a single JSON report and can be run after the full pilot completes.

```text
python offline.py --output fresh
python offline.py --output fresh-repeat
python verify.py fresh fresh-repeat
python exact_control.py --output fresh/exact_classical_control.json
```

The settings and protocol separate the training audit, calibration and evaluation periods. Candidate trees are frozen and hashed before evaluation in each chronology. The earlier dates of the dry-calibration check and the later use of 2024 labels are fixed in `settings.json`. `results/chronology.json` includes individual prototypes, calibration parameters, class counts, dated out-of-fold training limits and model hashes. `results/scores.json` contains all per-seed, per-cohort and alert metrics. `results/timing.json` separates offline map creation and retrieval, tree fitting/calibration, steady local inference and wall clock.

The exact classical control is an additional representation equivalence check. It does not affect training or results for the matched-width Fourier arm. CPU timing and timestamp metadata change on repetition. The deterministic output comparison concerns the scientific results and the archived prediction and state arrays. `research-note.md` is a research deliverable and does not modify previous manuscripts.
