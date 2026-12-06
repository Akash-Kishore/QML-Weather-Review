"""Archive the configured USGS series and metadata without editing existing inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import time

import pandas as pd
import requests


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open('rb') as file:
        from hashlib import file_digest
        return file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def get(url, cfg, **kwargs):
    for attempt in range(cfg['attempts']):
        try:
            response = requests.get(url, timeout=tuple(cfg['timeout_seconds']), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt + 1 == cfg['attempts']:
                raise
            time.sleep(2 ** (attempt + 1))


def archive(root, config, key):
    station = config['stations'][key]
    usgs = config['usgs']
    target = root / station['raw']
    target.mkdir(parents=True, exist_ok=True)
    if 'archive' in station:
        source = root.parent / station['archive']
        for item in source.iterdir():
            if item.is_file():
                shutil.copy2(item, target / item.name)
        return
    base = usgs['endpoint']
    constant = dict(monitoring_location_id=station['id'], parameter_code=usgs['parameter'])
    metadata = get(f'{base}/time-series-metadata/items', usgs,
                   params=dict(constant, limit=usgs['metadata_limit'], f='json'))
    history = get(station['history_url'], usgs)
    location = get(f'{base}/monitoring-locations/items/{station["id"]}', usgs, params={'f': 'json'})
    metadata_records = []
    for name, response in [('series_metadata.json', metadata), ('station_history.pdf', history), ('location.json', location)]:
        (target / name).write_bytes(response.content)
        metadata_records.append(dict(file=name, url=response.url, retrieved_utc=utc_now(),
                                     sha256=digest(target / name)))
    write_json(target / 'metadata_manifest.json', metadata_records)

    def annual(year):
        path = target / f'stage_{year}.csv.gz'
        record = target / f'stage_{year}.json'
        if path.is_file() and record.is_file():
            existing = json.loads(record.read_text(encoding='utf-8'))
            if digest(path) != existing['sha256_gzip']:
                raise ValueError(f'Checksum mismatch in {path}')
            return existing
        period = f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z'
        response = get(f'{base}/continuous/items', usgs, params=dict(constant, f='csv',
                       time_series_id=station['series'], datetime=period, limit=usgs['row_limit']))
        frame = pd.read_csv(BytesIO(response.content), dtype=str)
        if not 0 < len(frame) < usgs['row_limit'] or 'next' in response.links:
            raise ValueError(f'Empty or paginated {year} response ({len(frame)} rows)')
        for column, expected in [('monitoring_location_id', station['id']), ('time_series_id', station['series']),
                                 ('parameter_code', usgs['parameter']), ('unit_of_measure', usgs['unit'])]:
            if set(frame[column]) != {expected}:
                raise ValueError(f'{year} has unexpected {column}')
        path.write_bytes(gzip.compress(response.content, compresslevel=6, mtime=0))
        info = dict(year=year, url=response.url, retrieved_utc=utc_now(), rows=len(frame),
                    approval_status=frame.approval_status.fillna('<missing>').value_counts().to_dict(),
                    qualifiers=frame.qualifier.fillna('<none>').value_counts().to_dict(),
                    sha256_response=sha256(response.content).hexdigest(), sha256_gzip=digest(path))
        write_json(record, info)
        print(year, len(frame), info['approval_status'], flush=True)
        return info

    years = range(int(config['splits']['train'][0][:4]), int(config['splits']['test'][1][:4]))
    with ThreadPoolExecutor(max_workers=usgs['workers']) as workers:
        records = list(workers.map(annual, years))
    write_json(target / 'manifest.json', records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--station', required=True)
    args = parser.parse_args()
    config = json.loads((args.root / 'config.json').read_text(encoding='utf-8'))
    usage = shutil.disk_usage(args.root)
    storage = config['storage']
    if (storage['project_d_start_bytes'] + storage['projected_new_bytes'] >= storage['d_project_cap_bytes']
            or storage['known_project_c_start_bytes'] >= storage['c_project_cap_bytes']
            or usage.free < storage['projected_new_bytes']):
        raise SystemExit('Projected write exceeds storage allowance')
    archive(args.root, config, args.station)
