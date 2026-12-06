# Reproduce the flood event library

Use the project's existing scientific Python environment. The archived run used Python 3.13.18, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, PyTorch 2.14.0+cpu, requests 2.34.2, Matplotlib 3.10.0 and threadpoolctl 3.5.0. Keep `Iowa Flood Replay`, `Fort Dodge HQCNN`, `Cedar Rapids Benchmark`, and `Offline Flood Learning` as siblings of this directory. `legacy_inputs.json` pins their reused code and evidence. Only the classical statevector simulator runs for the HQCNN comparator. The full archive and the rerun each fit comfortably within the storage limits, without a GPU or an API key.

From this directory, run the pinned data and exact repeat in new directories. This step works offline.

```powershell
python -B run.py --data local-library --results local-results
python -B run.py --data local-repeat-library --results local-repeat-results
python -B verify.py --data local-library --results local-results --repeat-data local-repeat-library --repeat-results local-repeat-results
python -B plot_cases.py --data local-library --results local-results
python -B precipitation.py
```

The stored results can be verified with `python -B verify.py --output local-verification.json`. The full repeat check reports eight matching data and result artifacts, with timings excluded. The published figure is based on saved rankings and the verified guidance pairs. File provenance carries retrieval time, exact request URL, and checksums. Timing comparisons use the named CPU implementations and the pinned Python process. Source coverage is audited at site-year scale, and actual hour-bin support is preserved at event scale.

To take a new snapshot, run `python -B acquire.py --output new-snapshot`, then point `run.py` and `verify.py` at it with `--raw new-snapshot` and fresh output directories. New responses may contain revised stage or forecast data. The canonical figure uses the pinned archive. To reacquire the separate, post-score Wapsipinicon weather source check, run `python -B precipitation.py --download-wapsipinicon-case --supplemental new-weather-sample --output new-weather-audit.json`. That source supplement is evidence for the dated example and does not feed scoring features.

| Deliverable | File |
|---|---|
| Definitions, cohort selection, and release thresholds | [Protocol](protocol.md), [settings](settings.json), [split record](data/library/split_record.json) |
| Pinned source responses and provenance | [Raw manifest](data/raw/provenance.json), [weather supplement](data/weather-supplement/provenance.json) |
| Event records and observed data | [Events](data/library/events.json), [guidance pairs](data/library/guidance_pairs.csv.gz), [hydrographs](data/library/hydrographs.npz) |
| Availability evidence | [Gage and guidance coverage](data/library/archive_coverage.csv), [precipitation source audit](data/precipitation_audit.json) |
| Saved review lists, metrics, timings and verification | [Review lists](results/rankings.json), [metrics](results/retrieval_metrics.csv), [timings](results/offline_timing.csv), [verification](results/verification.json) |
| Conclusions and examples | [Research note](research-note.md), [cases](results/retrieval_examples.json), [figure](results/retrieval_cases.png), [forecast-transfer gate](results/forecast_eligibility.json) |
