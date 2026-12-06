"""Capture a bounded, checksummed archive from USGS, NOAA, and Iowa State IEM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'settings.json').read_text(encoding='utf-8'))
USGS = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/'
HML = 'https://mesonet.agron.iastate.edu/cgi-bin/request/hml.py'
NOAA = 'https://api.water.noaa.gov/nwps/v1/gauges/'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(data):
    return sha256(data).hexdigest()


def fetch(root, name, url, params=None, headers=None, limit=14_000_000):
    with requests.Session() as client:
        client.mount('https://', HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0.5,
                     status_forcelist=(429, 500, 502, 503, 504))))
        with client.get(url, params=params, headers=headers, timeout=(12, 45), stream=True) as response:
            record = {'request_url': response.request.url, 'resolved_url': response.url,
                      'http_status': response.status_code, 'last_modified_header': response.headers.get('Last-Modified'),
                      'retrieved_utc': datetime.now(timezone.utc).isoformat()}
            if not response.ok:
                return None, record
            if headers and response.status_code != 206:
                raise ValueError(f'Byte range ignored for {name}')
            if headers:
                requested = headers['Range'].removeprefix('bytes=')
                if not response.headers.get('Content-Range', '').startswith(f'bytes {requested}/'):
                    raise ValueError(f'Unexpected Content-Range for {name}')
            data = bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > limit:
                    raise ValueError(f'Download exceeded limit for {name}')
    data = bytes(data)
    path = root / (name + '.gz')
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(data, mtime=0)
    path.write_bytes(compressed)
    record.update(path=path.relative_to(root).as_posix(), bytes=len(data), sha256=digest(data),
                  gzip_sha256=digest(compressed))
    return data, record


def weather(root, sample):
    init = datetime.fromisoformat(sample['initialization'])
    sites = [item['site'] for item in CFG['weather_samples'] if item['initialization'] == sample['initialization']]
    date = init.strftime('%Y%m%d')
    base = f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{date}/conus/hrrr.t00z.wrfsfcf06.grib2'
    prefix = f'weather/{date}'
    idx, idx_record = fetch(root, prefix + '-hrrr.idx', base + '.idx')
    records = [{'kind': 'HRRR_index', 'initialization_utc': init.isoformat(), 'sample_sites': sites, **idx_record}]
    if idx:
        lines = idx.decode().splitlines()
        target = next((i for i, line in enumerate(lines)
                       if f'd={date}00:APCP:surface:0-6 hour acc fcst:' in line), None)
        if target is not None and target + 1 < len(lines):
            first, stop = (int(lines[i].split(':')[1]) for i in (target, target + 1))
            payload, record = fetch(root, prefix + '-hrrr-apcp.grib2', base,
                                    headers={'Range': f'bytes={first}-{stop-1}'}, limit=3_000_000)
            if payload and (not payload.startswith(b'GRIB') or not payload.endswith(b'7777')):
                raise ValueError('HRRR record is incomplete')
            records.append({'kind': 'HRRR_forecast_APCP', 'sample_sites': sites, 'initialization_utc': init.isoformat(),
                            'valid_end_utc': (init + timedelta(hours=6)).isoformat(), 'index_record': lines[target],
                            'byte_range': [first, stop - 1], 'original_publication_or_receipt_utc': None, **record})
    stage_iv = f'https://water.noaa.gov/resources/downloads/precip/stageIV/{init:%Y/%m/%d}/ncep_stage_iv_source_files_{date}.tar'
    qpe, qpe_record = fetch(root, prefix + '-stageiv.tar', stage_iv, limit=5_000_000)
    members = []
    if qpe:
        with tarfile.open(fileobj=io.BytesIO(qpe)) as archive:
            members = archive.getnames()
    records.append({'kind': 'Stage_IV_retrospective_QPE', 'sample_sites': sites, 'archive_date': date,
                    'members': members, 'original_publication_or_receipt_utc': None, **qpe_record})
    return records


def station_metadata(root, number):
    query = {'monitoring_location_id': f'USGS-{number}', 'parameter_code': '00065', 'f': 'json'}
    data, record = fetch(root, f'usgs/{number}-metadata.json', USGS + 'time-series-metadata/items', query)
    if data is None:
        raise ValueError(f'No series metadata for USGS {number}: {record}')
    matches = [f['properties'] for f in json.loads(data)['features']
               if f['properties']['primary'] == 'Primary' and f['properties']['computation_identifier'] == 'Instantaneous'
               and f['properties']['unit_of_measure'] == 'ft']
    if len(matches) != 1:
        raise ValueError(f'Series metadata ambiguous for USGS {number}')
    return matches[0]['id'], {'kind': 'USGS_metadata', 'usgs_site': number, **record}


def gage(root, number, series, year, start, end):
    query = {'monitoring_location_id': f'USGS-{number}', 'parameter_code': '00065', 'time_series_id': series,
             'datetime': f'{start}T00:00:00Z/{end}T00:00:00Z', 'f': 'csv', 'limit': 45000}
    data, record = fetch(root, f'usgs/{number}-{year}.csv', USGS + 'continuous/items', query)
    rows = data.count(b'\n') - 1 if data else 0
    if rows >= 45000:
        raise ValueError(f'USGS results may be truncated for {number} {year}')
    if data and not data.startswith(b'x,y,time_series_id,'):
        raise ValueError(f'Unexpected response for {number} {year}')
    return [{'kind': 'USGS_stage', 'usgs_site': number, 'year': year, 'series_id': series, 'rows': rows, **record}]


def guidance(root, site, year, start, end):
    params = {'station': site, 'sts': start + 'T00:00Z', 'ets': end + 'T00:00Z',
              'fmt': 'csv', 'kind': 'forecasts', 'tz': 'UTC'}
    data, record = fetch(root, f'hml/{site}-{year}.csv', HML, params)
    empty_hml = data and data.startswith(b'station,issued,') and len(data.splitlines()) == 1
    if data and not (data.startswith(b'station,issued[UTC],') or empty_hml):
        raise ValueError(f'Unexpected HML format for {site} {year}')
    return [{'kind': 'IEM_archived_NWS_HML_guidance', 'site': site, 'year': year,
             'rows': data.count(b'\n') - 1 if data else 0, **record}]


def main(root):
    if (root / 'provenance.json').exists():
        raise FileExistsError('Use a new directory to acquire a new vintage')
    manifest = []
    tasks = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for site, info in CFG['sites'].items():
            _, record = fetch(root, f'noaa/{site}.json', NOAA + site)
            manifest.append({'kind': 'NWPS_gage_metadata', 'site': site, **record})
            numbers = [info['local'], info['upstream']]
            catalog = list(pool.map(lambda number: station_metadata(root, number), numbers))
            manifest += [record for _, record in catalog]
            years = [2024] if info['role'] == 'regression' else range(info['first_year'], CFG['last_year'] + 1)
            for year in years:
                start, end = (f'{year}-02-22', f'{year}-11-08') if info['role'] != 'regression' else ('2024-06-10', '2024-07-12')
                tasks.extend(pool.submit(gage, root, number, series, year, start, end)
                             for number, (series, _) in zip(numbers, catalog))
                tasks.append(pool.submit(guidance, root, site, year, start, end))
        weather_by_init = {s['initialization']: s for s in reversed(CFG['weather_samples'])}
        tasks.extend(pool.submit(weather, root, s) for s in weather_by_init.values())
        for name, report in CFG['reports'].items():
            _, record = fetch(root, f'reports/{name}.html', report['url'])
            manifest.append({'kind': 'official_event_report', 'case': name, **record})
        for task in tasks:
            manifest.extend(task.result())
    write_json(root / 'provenance.json', {'snapshot_policy': 'Final archived observations and archived guidance. Source clock and availability assumptions are described in protocol.md.',
                                         'settings_sha256': digest((ROOT / 'settings.json').read_bytes()), 'requests': manifest})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'raw')
    main(parser.parse_args().output.resolve())
