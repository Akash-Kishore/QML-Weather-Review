# Reproduce the Fort Dodge adapter experiment

This bundle includes the original run code and pinned inputs. Extract to a writable directory with at least 0.5 GB free. Use the Python, package versions and CPU backend in `frozen/environment.json`. The original used Python 3.13.18, PyTorch 2.14.0+cpu, NumPy 2.1.3, SciPy 1.15.3 and two PyTorch intra-op threads. Use the frozen raw files for exact reproduction. USGS may revise observations over time.

## Verify the archived run

From the extracted folder, check the SHA-256 manifest. The single-space separator used here is followed by an asterisk before the relative filename. On platforms with GNU `sha256sum`, run `sha256sum -c SHA256SUMS.txt`. In PowerShell use the following.

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $name = $_ -split ' \*', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $name).Hash -ine $expected) {
        throw "Checksum mismatch $name"
    }
}
python run.py verify-seal
python verify.py
```

`verify.py` recomputes the Student-t NLL from archived means, scales and degrees of freedom with the log-gamma expression, recalculates coverage, MAE and width, and builds block intervals with independent daily prefix sums. It also checks the archived replay from disk. Each `predictions_<seed>.npz` has `issue_utc_ns`, `target_ft`, `target_n`, `cadence_minutes`, and one `N × 6` float64 array per arm and budget. The column names in `columns` give the schema. `B0_0` is the frozen reference. The three predictions archives have the same issue and target arrays. `results/contrasts.json` gives paired effects, per-seed contrasts and intervals. `results/seed_scores.csv` has every fit's score and calibration factor.

## Replay verification in a working copy

Rename the saved `replay` directory in a disposable copy before replaying so the new score-open timestamp has a fresh destination. Set temporary and Matplotlib cache paths to local working storage if needed.

```powershell
Rename-Item -LiteralPath replay -NewName replay-archived
python run.py replay-fit
python run.py replay-score
python verify.py
python report.py
Set-Location manuscript
tectonic manuscript.tex
```

The first command under Python refits the first seed in the frozen configuration, including all its adapter fits and calibration. The second regenerates all frozen forecasts and results. The expected replay exactly matches the original seed's fitted tensors, validation, and calibration. Forecast arrays and paired score files agree exactly. Cross-platform builds may introduce floating-point differences, with tolerances in `config.json`.

## Refit all seeds from the pinned observations

Run the following script from the bundle root. It creates a disposable `refit` working directory with a fresh audit, the three base fits, every adapter trial, the validation comparator selection, and final scoring. The archived seal and results remain intact. The original-run eight-hour clock in `run.py` applies to the recorded experiment. This reproduction uses the same computational functions and logs its work at a new time.

```python
from pathlib import Path
import shutil
import sys
from data import load_json, prepare

bundle = Path.cwd()
cfg = load_json(bundle / 'config.json')
key = load_json(bundle / cfg['paths']['derived'] / 'station_decision.json')['station_key']
root = bundle / 'refit'
root.mkdir(exist_ok=False)
raw = cfg['stations'][key]['raw']
shutil.copytree(bundle / raw, root / raw)
sys.path.insert(0, str(bundle / 'reused'))
from model import configure, fit, select_families
from score import score

limits = configure(cfg)
frozen = root / cfg['paths']['frozen']
prepare(root, cfg, key)
fit(root, cfg, frozen)
select_families(cfg, frozen)
score(root, cfg, frozen, root / cfg['paths']['results'], key)
limits.restore_original_limits()
```

The original execution used `python -u acquire.py --station fort_dodge`, `python -u run.py audit --station fort_dodge`, `python -u run.py fit`, `python -u run.py seal`, `python -u run.py score`, `python -u run.py replay-fit`, `python -u run.py replay-score`, `python -u verify.py`, and `python -u report.py`. The source snapshots and approval flags are under `raw/`. `derived/` contains only development arrays, sample dates and audit records. The seal digest is in `frozen/seal.sha256`, outside the results directory, with test access separately logged at `results/test_access.json`. The chronological partitions, engineering choices and numerical tolerances are in the frozen protocol and resolved configuration. Earlier results come from the supplied evidence files under `evidence/`.
