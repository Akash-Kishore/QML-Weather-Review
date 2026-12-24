# Quantum machine learning for weather hazards: A decade of evidence and a river-flood replay

**The manuscript is unpublished.**

This repository accompanies a critical review of quantum machine learning for weather and hydrometeorological hazards and a 24-hour river-stage exceedance replay at Fort Dodge, Iowa. It preserves the tested classical anchor, matched Fourier and circuit-based comparisons, telemetry and finite-shot stress tests, and the limits of the operational proposal.

The public research files include the [16-page manuscript](Iowa%20Flood%20Replay/manuscript/quantum_weather_fort_dodge_manuscript.pdf), its [LaTeX source and vector figures](Iowa%20Flood%20Replay/manuscript), and the [evidence map](EVIDENCE.md). The protocols, source ledger, forecast traces, tests and timing records are the companion reproducibility materials. The numerical experiments use archived streamgage observations and ran on a classical CPU, including the circuit simulator.

## Repository guide

| Directory | Role |
|---|---|
| [Iowa Flood Replay](Iowa%20Flood%20Replay) | Primary manuscript, source ledger, frozen replay, review viewer, timing, figures and verification code |
| [Fort Dodge HQCNN](Fort%20Dodge%20HQCNN) | Parent binary forecaster and matched branch controls, fitted models and held-out scores |
| [Candidate B](Candidate%20B) | Earlier training-only adapter and label-budget experiment, including the stronger classical control |
| [Cedar Rapids Benchmark](Cedar%20Rapids%20Benchmark) | Two-gage continuous-stage comparison, GRU and compression-gate experiments, and ungated diagnostics |
| [Offline Flood Learning](Offline%20Flood%20Learning) | Follow-up on analogue weighting, classical exact-circuit control, and frozen vs. refreshed forecasts |
| [Flood Event Library](Flood%20Event%20Library) | Follow-up on held-out event retrieval, precipitation availability, and the blocked forecast-transfer gate |
| [River Level Comparison](River%20Level%20Comparison) | Later separate study: six controlled comparisons of small quantum and classical models on hourly levels of 80 United States rivers, with the unpublished [manuscript](River%20Level%20Comparison/manuscript), rules, code, results and checks |

River Level Comparison has its own [README](River%20Level%20Comparison/README.md), checksums and check program. Its [license files](River%20Level%20Comparison/LICENSES.md) (MIT for code, CC BY 4.0 for results) cover that folder only. Its manuscript is not under an open license.

The follow-up experiments are reported under their own protocols. Their endpoints, periods, and eligible examples differ. In the primary replay the nominal Brier losses were 0.00127 for boosted trees, 0.00248 for the Fourier pool and 0.00273 for the HQCNN pool. The paired HQCNN-minus-Fourier interval spans zero. The measured configuration did not establish a quantum advantage. Exact values, evaluation cohorts, and the negative and inconclusive follow-up results are linked in the [evidence map](EVIDENCE.md).

## Setup and quick checks

Use Python 3.13 and a CPU environment matching [the recorded dependencies](requirements.txt). The archived runs used Python 3.13.18 and the CPU version of PyTorch. Use Tectonic or a compatible TeX distribution to compile the manuscript. Existing trusted model files use PyTorch and joblib serialization.

```sh
python -m venv .venv
# Activate .venv, then install the archived package versions.
python -m pip install -r requirements.txt
python -B verify_release.py
```

`verify_release.py` checks the distributed file digests and independently recalculates Brier loss and the below-stage flag counts from saved primary replay predictions. For the manuscript source check, run `tectonic manuscript.tex` from `Iowa Flood Replay/manuscript`. Run output-generating commands in a working copy. The [published-file manifest](MANIFEST.json) pins the release copy of each file.

To run the sealed forecast and full replay, first fetch the linked USGS station-history PDF through `python -B fetch_reference.py`. The script verifies the SHA-256 in the [official-source manifest](Candidate%20B/raw/fort_dodge/metadata_manifest.json) before saving the file. The PDF is a dependency of the original evidence seal. Then from `Iowa Flood Replay` run `python -B replay.py --output local-run` for a full replay, or `python -B serve.py --self-test local-service-verification.json` for the loopback service check. See the [replay guide](Iowa%20Flood%20Replay/REPRODUCE.md) for options and additional verification commands. Forecast replays use final screened gage measurements as a retrospective stream. Their historical publication and receipt times are unknown.

The [data and reproducibility notes](DATA.md) explain which inputs are pinned, which sources should be retrieved externally, and what the release checks establish. The repository is a research artifact and its review flags are experimental.
