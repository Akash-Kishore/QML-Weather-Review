"""Data audit and causal feature construction for the Cedar Rapids hindcast."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SPLITS = {
    "train": ("2008-01-01", "2018-01-01"),
    "select": ("2018-01-01", "2020-01-01"),
    "calibrate": ("2020-01-01", "2021-01-01"),
    "test": ("2021-01-01", "2026-01-01"),
}
FEATURES = ["stage", "change_6h", "change_24h", "max_72h_offset"]
def calendar(minutes=15):
    return pd.date_range("2008-01-01", "2026-01-01", inclusive="left", freq=f"{minutes}min", tz="UTC")

def load_stage(data=DATA, minutes=15):
    grid = calendar(minutes)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert [item["year"] for item in manifest] == list(range(2008, 2026))
    tables = []
    for item in manifest:
        path = data / f"stage_{item['year']}.csv.gz"
        assert sha256(path.read_bytes()).hexdigest() == item["sha256_gzip"]
        tables.append(pd.read_csv(path, usecols=["time", "value", "approval_status", "qualifier"]))
    rows = pd.concat(tables, ignore_index=True)
    rows["time"] = pd.to_datetime(rows["time"], utc=True, format="mixed")
    rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
    value_ok = np.isfinite(rows["value"])
    approved = rows["approval_status"].eq("Approved")
    unqualified = rows["qualifier"].isna()
    on_grid = rows["time"].eq(rows["time"].dt.floor(f"{minutes}min"))
    usable = rows.loc[value_ok & approved & unqualified & on_grid, ["time", "value"]]
    grouped = usable.groupby("time")["value"].agg(["min", "max", "size"])
    consistent = grouped["min"].eq(grouped["max"])
    stage = grouped.loc[consistent, "min"].reindex(grid)
    deltas = grouped.index.to_series().diff().dt.total_seconds().div(60)
    qa = {
        "raw_rows": len(rows), "approved": int(approved.sum()),
        "nonfinite": int((~value_ok).sum()), "qualified": int((~unqualified).sum()),
        "off_grid": int((~on_grid).sum()),
        "duplicate_rows_after_quality_mask": int(grouped["size"].sub(1).sum()),
        "conflicting_timestamps_after_quality_mask": int((~consistent).sum()),
        "valid_slots": int(stage.notna().sum()), "expected_slots": len(grid), "cadence_minutes": minutes,
        "typical_intervals_minutes": {str(k): int(v) for k,v in Counter(deltas.dropna()).most_common(6)},
    }
    return stage.to_numpy(dtype=np.float64), qa

def window_status(values, max_missing):
    good = np.isfinite(values)
    width = max_missing + 1
    gaps = ~good
    long_gap = np.logical_and.reduce(
        [gaps[:, i:i+gaps.shape[1]-width+1] for i in range(width)]
    ).any(axis=1)
    return good.sum(axis=1), long_gap, np.where(good, values, -np.inf).max(axis=1)

def make_cases(stage, delay_hours=0, minutes=15):
    """Use only information available through the delayed observation cutoff."""
    grid = calendar(minutes)
    assert len(grid) == len(stage)
    hourly = 60 // minutes
    day = 24 * hourly
    past = 3 * day
    delay = hourly * delay_hours
    max_missing = 45 // minutes
    positions = np.arange(past + delay, len(stage) - day, hourly)
    parts = []
    for offsets in np.array_split(positions, (len(positions) // 4096) + 1):
        obs = offsets - delay
        y_count, y_gap, y_max = window_status(stage[offsets[:, None] + np.arange(1, day+1)], max_missing)
        n24, gap24, max24 = window_status(stage[obs[:, None] + np.arange(1-day, 1)], max_missing)
        n72, gap72, max72 = window_status(stage[obs[:, None] + np.arange(1-past, 1)], max_missing)
        current = stage[obs]
        prev6 = stage[obs - 6*hourly]
        prev24 = stage[obs - day]
        history = (n24 >= np.ceil(0.95*day)) & (~gap24) & (n72 >= np.ceil(0.95*past)) & (~gap72)
        history &= np.isfinite(current) & np.isfinite(prev6) & np.isfinite(prev24)
        target_ok = (~y_gap) & np.isfinite(stage[offsets + day]) & (y_count >= np.ceil(0.90*day))
        include = history & target_ok
        parts.append(pd.DataFrame({
            "issue": grid[offsets[include]], "stage": current[include],
            "change_6h": (current-prev6)[include], "change_24h": (current-prev24)[include],
            "max_72h_offset": (max72-current)[include], "max_24h": max24[include],
            "target": y_max[include], "target_n": y_count[include],
        }))
    result = pd.concat(parts, ignore_index=True).set_index("issue")
    result.attrs.update(slots_per_day=day, cadence_minutes=minutes)
    assert result.index.is_monotonic_increasing and result.index.is_unique
    assert np.isfinite(result.to_numpy()).all()
    return result

def segment(cases, name, minimum=None):
    if minimum is None:
        minimum = int(np.ceil(0.95*cases.attrs["slots_per_day"]))
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in SPLITS[name])
    mask = (cases.index >= lo) & (cases.index + pd.Timedelta(hours=24) < hi)
    result = cases.loc[mask & (cases["target_n"] >= minimum)].copy()
    assert result.index.min() >= lo and result.index.max() + pd.Timedelta(hours=24) < hi
    return result

def verify_windows(stage, cases):
    minutes = cases.attrs["cadence_minutes"]
    grid = calendar(minutes)
    hourly = 60 // minutes
    day = 24 * hourly
    rng = np.random.default_rng(9812)
    subset = cases.iloc[rng.choice(len(cases), size=64, replace=False)]
    for issue, row in subset.iterrows():
        i = grid.get_loc(issue)
        want = [stage[i], stage[i]-stage[i-6*hourly], stage[i]-stage[i-day],
                np.nanmax(stage[i-3*day+1:i+1])-stage[i]]
        assert np.allclose(row[FEATURES].to_numpy(dtype=float), want)
        assert np.isclose(row["max_24h"], np.nanmax(stage[i-day+1:i+1]))
        assert np.isclose(row["target"], np.nanmax(stage[i+1:i+day+1]))
        assert row["target_n"] == int(np.isfinite(stage[i+1:i+day+1]).sum())
    probe = next(iter(segment(cases, "train").index))
    index = grid.get_loc(probe)
    changed = stage.copy()
    changed[index+1:index+day+1] = 99.0
    perturbed = make_cases(changed, minutes=minutes).loc[probe]
    assert (perturbed[FEATURES] == cases.loc[probe, FEATURES]).all()
    assert perturbed["target"] == 99.0 and cases.loc[probe, "target"] != 99.0
    split_ranges = {part: segment(cases, part).index for part in SPLITS}
    parts = list(SPLITS)
    for before, after in zip(parts, parts[1:]):
        assert split_ranges[before].max() + pd.Timedelta(hours=24) < split_ranges[after].min()
    return {"direct_windows": len(subset), "future_perturbation": "passed", "split_purge": "passed"}

def record_audit(stage, qa, cases, results=RESULTS):
    grid = calendar(qa["cadence_minutes"])
    qa["window_checks"] = verify_windows(stage, cases)
    qa["segments"] = {
        name: {"issues": len(subset), "first_issue": subset.index.min().isoformat(),
               "last_issue": subset.index.max().isoformat()}
        for name in SPLITS if not (subset := segment(cases, name)).empty
    }
    qa["per_year"] = {
        int(year): {"usable_slots": int(np.isfinite(stage[grid.year == year]).sum()),
                    "expected_slots": int((grid.year == year).sum())}
        for year in range(2008, 2026)
    }
    (results / "data_audit.json").write_text(json.dumps(qa, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(qa, indent=2), flush=True)

def main():
    stage, qa = load_stage()
    record_audit(stage, qa, make_cases(stage))

if __name__ == "__main__":
    main()
