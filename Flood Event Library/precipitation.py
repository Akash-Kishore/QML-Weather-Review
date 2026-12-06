"""Audit precipitation archive clocks and HRRR coverage at the named river gages."""
import argparse
from datetime import datetime, timedelta, timezone
import gzip
import io
import math
from pathlib import Path
import tarfile

from acquire import ROOT, digest, fetch, weather, write_json
from library import RAW, pinned_manifest
import json


WAPSIPINICON = [{'initialization': '2024-07-02T00:00:00Z', 'site': 'DEWI4'}]
WAPSIPINICON_REPORT = 'https://www.weather.gov/dvn/summary_07022024'


def payload(root, row):
    contents = gzip.decompress((root / row['path']).read_bytes())
    assert digest(contents) == row['sha256']
    return contents


def grib2_sections(data):
    assert data[:4] == b'GRIB' and data[7] == 2 and data[-4:] == b'7777'
    assert integer(data[8:16]) == len(data)
    sections = {}
    i = 16
    while i < len(data) - 4:
        n = integer(data[i:i + 4])
        assert 5 <= n <= len(data) - i - 4
        sections[data[i + 4]] = data[i:i + n]
        i += n
    return sections


def integer(value):
    return int.from_bytes(value, 'big')


def grib_clock(value):
    return datetime(integer(value[:2]), *value[2:7], tzinfo=timezone.utc)


def hrrr_grid_position(grid, lat, lon):
    # HRRR GRIB2 grid template 3.30 uses a spherical Lambert conformal grid (shape code 6).
    assert integer(grid[12:14]) == 30 and grid[14] == 6 and grid[64] == 64
    width, height = integer(grid[30:34]), integer(grid[34:38])
    lat1, lon1, lov = (integer(grid[i:i + 4]) / 1e6 for i in (38, 42, 51))
    dx, dy = (integer(grid[i:i + 4]) / 1000 for i in (55, 59))
    parallel = integer(grid[65:69]) / 1e6
    assert parallel == integer(grid[69:73]) / 1e6
    phi = math.radians(parallel)
    exponent = math.sin(phi)
    factor = 6371229 * math.cos(phi) * math.tan(math.pi / 4 + phi / 2) ** exponent / exponent

    def project(latitude, longitude):
        rho = factor / math.tan(math.pi / 4 + math.radians(latitude) / 2) ** exponent
        angle = exponent * math.radians((longitude - lov + 180) % 360 - 180)
        return rho * math.sin(angle), -rho * math.cos(angle)

    first_x, first_y = project(lat1, lon1)
    x, y = project(lat, lon)
    col, row = round((x - first_x) / dx), round((y - first_y) / dy)
    assert 0 <= col < width and 0 <= row < height
    return [col, row], [width, height]


def qpe_metadata(value):
    if value[7] == 2:
        sections = grib2_sections(value)
        product = sections[4]
        assert integer(product[7:9]) == 8 and product[46] == 1 and product[48] == 1 and integer(product[49:53]) == 24
        return grib_clock(product[34:41]) - timedelta(days=1), grib_clock(product[34:41])
    assert value.startswith(b'GRIB') and value[7] == 1
    pds = value[8:]
    year = (pds[24] - 1) * 100 + pds[12]
    assert pds[17] == 1 and pds[18] == 0 and pds[19] == 24 and pds[20] == 4
    start = datetime(year, *pds[13:17], tzinfo=timezone.utc)
    return start, start + timedelta(days=1)


def audit(raw, supplemental, download):
    archived = pinned_manifest(raw)
    supplemental_manifest = supplemental / 'provenance.json'
    if download:
        if supplemental_manifest.exists():
            raise FileExistsError(supplemental_manifest)
        records = weather(supplemental, WAPSIPINICON[0])
        for record in records:
            record['sample_sites'] = ['DEWI4']
        _, report = fetch(supplemental, 'reports/wapsipinicon_2024.html', WAPSIPINICON_REPORT)
        records.append({'kind': 'official_event_report', 'case': 'wapsipinicon_2024', **report})
        write_json(supplemental_manifest, {'requests': records})
    archives = [(raw, archived['requests'])]
    if supplemental_manifest.exists():
        archives.append((supplemental, json.loads(supplemental_manifest.read_text(encoding='utf-8'))['requests']))
    verified = []
    for root, records in archives:
        for record in records:
            kind = record['kind']
            if 'path' not in record or kind not in ('HRRR_forecast_APCP', 'Stage_IV_retrospective_QPE', 'official_event_report'):
                continue
            source_file = root / record['path']
            content = (None if kind == 'official_event_report' and not source_file.exists()
                       else payload(root, record))
            source = root / record['path']
            relative = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
            info = {'kind': kind, 'source_path': relative.as_posix(),
                    'source_url': record['request_url'], 'original_receipt_utc': None}
            if kind == 'official_event_report':
                info['report_id'] = record['case']
            elif kind == 'HRRR_forecast_APCP':
                sections = grib2_sections(content)
                init = grib_clock(sections[1][12:19])
                valid = grib_clock(sections[4][34:41])
                assert init == datetime.fromisoformat(record['initialization_utc'])
                assert valid == datetime.fromisoformat(record['valid_end_utc']) and (valid - init).total_seconds() == 21600
                positions = {}
                for site in record['sample_sites']:
                    gage = json.loads(gzip.decompress((raw / f'noaa/{site}.json.gz').read_bytes()))
                    cell, shape = hrrr_grid_position(sections[3], gage['latitude'], gage['longitude'])
                    positions[site] = {'nwps_coordinates': [gage['latitude'], gage['longitude']], 'nearest_column_row': cell}
                info.update(initialization_utc=init.isoformat(), valid_end_utc=valid.isoformat(),
                            grid_columns_rows=shape, gages_inside_hrrr_grid=positions)
            else:
                with tarfile.open(fileobj=io.BytesIO(content)) as archive:
                    member = next(name for name in archive.getnames() if '/conus_' in name)
                    value = archive.extractfile(member).read()
                start, stop = qpe_metadata(gzip.decompress(value) if member.endswith('.gz') else value)
                info.update(accumulation_start_utc=start.isoformat(), accumulation_end_utc=stop.isoformat(), conus_member=member,
                            sample_sites=record['sample_sites'])
            verified.append(info)
    return {'checked_sources': verified, 'used_in_retrieval': False, 'used_as_issue_time_inputs': False,
            'scope': 'Archive point coverage and product clocks. No basin rainfall extraction or paired QPF/QPE residuals.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplemental', type=Path, default=ROOT / 'data' / 'weather-supplement')
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'precipitation_audit.json')
    parser.add_argument('--download-wapsipinicon-case', action='store_true')
    opts = parser.parse_args()
    write_json(opts.output, audit(RAW, opts.supplemental.resolve(), opts.download_wapsipinicon_case))
