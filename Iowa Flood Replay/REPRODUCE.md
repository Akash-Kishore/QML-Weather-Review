# Reproduce the Fort Dodge disaster replay

The study archive contains `Iowa Flood Replay`, `Fort Dodge HQCNN`, `Candidate B` and `Cedar Rapids Benchmark` as sibling directories. Keep their relative layout intact. The study is local and offline. It reconstructs a historical observation stream from pinned USGS responses. It generates no live or official warnings.

## Start with the results

Open `flood_replay.html` in a browser. The timeline advances one forecast hour at a time. Choose a telemetry scenario to see the available gage reading and the five model probabilities and flags. Retrospective context reveals future observed quantities for evaluation only. Model inputs never use those future values. The dashboard embeds archived predictions and requires no installation or network access.

The command below starts the optional loopback service, which runs the actual sealed models for the requested issue. Its local dashboard shows the precomputed traces. Its API computes a fresh forecast and decision from the same causal inputs. It listens only on `127.0.0.1`. Shut it down with Ctrl+C when finished.

```text
python serve.py
```

Example request on the machine running the service is `http://127.0.0.1:8765/api/forecast?scenario=nominal&index=55`. No files or settings are changed by a request. Use `--self-test results/check_service.json` to exercise an ephemeral loopback server and verify the API against saved predictions. The archived self-test record covers valid forecasts and abstentions.

## Run and verify

From `Iowa Flood Replay`, with the scientific Python environment on the path, run the following commands. The archived environment is Python 3.13.18, numpy 2.1.3, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, PyTorch 2.14.0+cpu, joblib 1.4.2, threadpoolctl 3.5.0, requests 2.34.2, and matplotlib 3.10.0. Forecast arithmetic uses the saved CPU implementation and two threads. Use model files only from a trusted copy of the archive. The pipeline checks the original model and raw data hashes before opening outcomes.

```text
python replay.py --output local-run
python replay.py --output local-repeat --skip-timing
python verify.py local-run local-repeat --output local-run/verification.json
python make_report.py --results local-run --manuscript manuscript --viewer local-replay.html
python serve.py --results local-run --dashboard local-replay.html --self-test local-run/service_verification.json
```

Each output directory must be new. CPU timing samples are excluded from exact replay equality. Both full run and repeat contain all fixed and perturbed prediction traces. `results/verification.json` documents the archived comparison, and `results/run_record.json` pins the executable study code and inputs. `settings.json` contains the knobs exercised. `protocol.md` states the scenario and decision rules. Use the `Fort Dodge HQCNN` reproduction guide to refit the original parent from the pinned data. `replay.py` independently runs three clones of each selected parent fit for timing and checks those trained results against the sealed parent values. Timing includes the selected final fit and recalibration. It excludes the original selection grid search, and service latency excludes input acquisition over an external network.

Compile the manuscript with `tectonic manuscript.tex` from the `manuscript` directory or with a compatible LaTeX installation. The supplied figures are vector outputs of `make_report.py`. Earlier work is archived for scope and provenance; the binary results should be interpreted separately from earlier continuous NLL and point-forecast results.

## Files to audit

- `results/replay_summary.json` contains the full scenario, seed, budget, adaptation, and event metrics.
- `results/traces.npz` contains issue times (Unix nanoseconds in UTC), underlying observed stage, unperturbed outcome maxima and native event hydrograph. Each scenario key contains probabilities, flags, latest input values, age, and availability. Shot predictions for each seed are included. Timing CSVs contain individual measurements.
- `results/verification.json` and `results/service_verification.json` record consistency. Timing is specific to the local machine and may differ on repeat. `source-ledger.md` documents the review and evidence boundaries.
