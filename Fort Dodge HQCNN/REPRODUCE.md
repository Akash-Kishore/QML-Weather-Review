# Fort Dodge HQCNN prototype

This archive accompanies *Hybrid quantum–classical temporal filters for river flood forecasting*. It contains the inputs and code behind the new binary exceedance experiment. Prior continuous-forecast results are included as cited evidence snapshots.

## Run in order

Extract the archive with its three sibling project directories intact. Open a shell in `Fort Dodge HQCNN` and use an existing scientific Python environment. The recorded environment is in `fitted/prefit.json`. This run also used `requests` 2.34.2, `threadpoolctl` 3.5.0 and Matplotlib 3.10.0. PyTorch used CPU. No API key, GPU, QPU or network download is necessary to score the pinned snapshots. The manuscript can be compiled with Tectonic or a compatible LaTeX engine from the `manuscript` directory.

```text
python experiment.py score --run fitted --results clean-score
python verify.py fitted results clean-score
python experiment.py fit --run clean-fit
python experiment.py score --run clean-fit --results refit-score
python verify.py clean-fit results refit-score
python make_report.py --results results --run fitted --manuscript manuscript
```

Output directories each need to be new. The verification command writes a verification record to its second directory argument. `fitted/fit.json` records the training development counts, exact selected settings, calibration parameters, frozen flag cutoffs and circuit checks. The score digest in `results/score_access.json` records the original verified prescore seal. `replay/score_access.json` belongs to the original repeat scoring run. Across compatible environments use the held-out score calculation and archived probabilities to assess numerical differences if bytewise results vary. Work with the frozen model files only from a trusted copy of the archive, because they are serialized Python models.

## Interpretation

The initial split failed a development-only event count. `initial_development_manifest.json` preserves that attempt and `protocol.md` explains the change. The new architecture and binary endpoint were analyzed on 2021–2025 at a previously studied gage. Reported temporal intervals describe conditional variation across archived test days. The three audited observed onsets all occurred in 2024. The workload threshold and one-hour lag are retrospective scenarios. See `results/scores.json` for reliability bin counts, cohort denominators, seed-specific results, lead times and false-flag counts.
