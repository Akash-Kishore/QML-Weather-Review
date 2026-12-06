"""Retrieve and pin USGS gage-height observations for the Cedar Rapids hindcast."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = "https://api.waterdata.usgs.gov/ogcapi/v1/collections"
SITE = "USGS-05464500"
SERIES = "dce20396189a49b5aa1c3b0cc6e76899"
PARAMETER = "00065"

def download(collection, params):
    for attempt in range(3):
        try:
            response = requests.get(f"{BASE}/{collection}/items", params=params, timeout=(20, 150))
            response.raise_for_status()
            return response
        except (requests.RequestException, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))

def archive_year(year, data_directory, site, series):
    path = data_directory / f"stage_{year}.csv.gz"
    sidecar = data_directory / f"stage_{year}.json"
    if path.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        assert sha256(path.read_bytes()).hexdigest() == previous["sha256_gzip"]
        return previous
    lo, hi = f"{year}-01-01T00:00:00Z", f"{year}-12-31T23:59:59Z"
    query = dict(monitoring_location_id=site, parameter_code=PARAMETER,
                 time_series_id=series, datetime=f"{lo}/{hi}", f="csv", limit=45000)
    response = download("continuous", query)
    compressed = gzip.compress(response.content, compresslevel=6, mtime=0)
    from io import BytesIO
    frame = pd.read_csv(BytesIO(response.content), dtype={"parameter_code": str, "statistic_id": str})
    if frame.empty or len(frame) >= query["limit"]:
        raise RuntimeError(f"Empty or page-limited response for {year}: {len(frame)}")
    if set(frame.time_series_id) != {series} or set(frame.monitoring_location_id) != {site}:
        raise RuntimeError(f"Response contains an unexpected station or series: {year}")
    if set(frame.parameter_code) != {PARAMETER} or set(frame.unit_of_measure) != {"ft"}:
        raise RuntimeError(f"Unexpected parameter or units: {year}")
    timestamps = pd.to_datetime(frame.time, utc=True, format="mixed")
    assert timestamps.min() >= pd.Timestamp(lo) and timestamps.max() <= pd.Timestamp(hi)
    status = {str(k): int(v) for k,v in frame.approval_status.value_counts(dropna=False).items()}
    qualifiers = {str(k): int(v) for k,v in frame.qualifier.value_counts(dropna=False).items()}
    record = {"year": year, "url": response.url, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
              "rows": len(frame), "first_utc": timestamps.min().isoformat(), "last_utc": timestamps.max().isoformat(),
              "approval_status": status, "qualifiers": qualifiers, "sha256_gzip": sha256(compressed).hexdigest()}
    path.write_bytes(compressed)
    sidecar.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(year, len(frame), status, qualifiers, flush=True)
    return record

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--site", choices=("cedar-rapids", "iowa-city"), default="cedar-rapids")
    options = args.parse_args()
    if options.site == "cedar-rapids":
        site, series, target = SITE, SERIES, DATA
    else:
        site, series, target = "USGS-05454500", "e304080d80614c4ba146b4a8b24b4f22", DATA / "iowa_city"
    target.mkdir(parents=True, exist_ok=True)
    metadata = download("time-series-metadata", dict(monitoring_location_id=site, parameter_code=PARAMETER, limit=30, f="json"))
    (target / "series_metadata.json").write_bytes(metadata.content)
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        records = list(pool.map(lambda year: archive_year(year, target, site, series), range(2008, 2026)))
    (target / "manifest.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
