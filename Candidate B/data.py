"""Verify snapshots and construct chronologically segregated forecast cases."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from acquire import digest, utc_now, write_json


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stamp(value):
    return pd.Timestamp(value, tz='UTC')


def calendar_features(index):
    hour = 2 * np.pi * index.hour.to_numpy() / 24
    year = index.year
    start = pd.to_datetime(year.astype(str) + '-01-01', utc=True)
    end = pd.to_datetime((year + 1).astype(str) + '-01-01', utc=True)
    fraction = 2 * np.pi * np.asarray((index - start) / (end - start))
    return np.column_stack((np.sin(hour), np.cos(hour), np.sin(fraction), np.cos(fraction)))


def raw_inventory(root, cfg, key):
    raw = root / cfg['stations'][key]['raw']
    return {str(path.relative_to(root).as_posix()): digest(path) for path in sorted(raw.iterdir()) if path.is_file()}


def build_stage(root, cfg, key):
    station, usgs, rules = cfg['stations'][key], cfg['usgs'], cfg['windows']
    raw = root / station['raw']
    manifest = load_json(raw / 'manifest.json')
    years = list(range(int(cfg['splits']['train'][0][:4]), int(cfg['splits']['test'][1][:4])))
    if [item['year'] for item in manifest] != years:
        raise ValueError('Archive years do not match configured study dates')
    metadata_path = raw / 'metadata_manifest.json'
    if metadata_path.exists():
        for item in load_json(metadata_path):
            if digest(raw / item['file']) != item['sha256']:
                raise ValueError(f'Metadata digest failure: {item["file"]}')
        location = load_json(raw / 'location.json')['properties']
        if location.get('agency_code') not in (None, 'USGS'):
            raise ValueError('Unexpected monitoring agency')
    records = [row['properties'] for row in load_json(raw / 'series_metadata.json')['features']]
    series, = [row for row in records if row['id'] == station['series']]
    for column, expected in [('monitoring_location_id', station['id']), ('parameter_code', usgs['parameter']),
                             ('unit_of_measure', usgs['unit']), ('statistic_id', usgs['statistic']),
                             ('computation_identifier', 'Instantaneous')]:
        if series[column] != expected:
            raise ValueError(f'Series metadata mismatch: {column}')

    parts = []
    for item in manifest:
        year = item['year']
        path = raw / f'stage_{year}.csv.gz'
        if digest(path) != item['sha256_gzip']:
            raise ValueError(f'Raw digest failure: {path}')
        if 'sha256_response' in item:
            if sha256(gzip.decompress(path.read_bytes())).hexdigest() != item['sha256_response']:
                raise ValueError(f'Response digest failure: {path}')
        frame = pd.read_csv(path, dtype=str)
        if len(frame) != item['rows']:
            raise ValueError(f'Unexpected row count: {path}')
        for column, expected in [('monitoring_location_id', station['id']), ('time_series_id', station['series']),
                                 ('parameter_code', usgs['parameter']), ('unit_of_measure', usgs['unit']),
                                 ('statistic_id', usgs['statistic'])]:
            if set(frame[column]) != {expected}:
                raise ValueError(f'Unexpected {column}: {path}')
        frame['time'] = pd.to_datetime(frame['time'], format='mixed', utc=True)
        if not frame.time.dt.year.eq(year).all():
            raise ValueError(f'Timestamps outside their annual snapshot: {path}')
        parts.append(frame[['time', 'value', 'approval_status', 'qualifier']])
    rows = pd.concat(parts, ignore_index=True)
    timestamps = pd.DatetimeIndex(rows.time.unique()).sort_values()
    deltas = timestamps.to_series().diff().dt.total_seconds() / 60
    recent = deltas.where(deltas.between(1 / 60, max(rules['candidate_native_minutes'])))
    cadence_records = []
    month_cadence = {}
    for month, values in recent.groupby(timestamps.strftime('%Y-%m')):
        counts = values.value_counts()
        total = int(counts.sum())
        best = None if counts.empty else float(counts.index[0])
        share = float(counts.iloc[0] / total) if total else 0.0
        assigned = (int(best) if best in rules['candidate_native_minutes']
                    and total >= rules['cadence_min_intervals'] and share >= rules['cadence_majority'] else 0)
        month_cadence[month] = assigned
        cadence_records.append(dict(month=month, mode_minutes=best, mode_share=share, short_intervals=total,
                                    assigned_minutes=assigned))

    values = pd.to_numeric(rows['value'], errors='coerce')
    approved = rows.approval_status.eq(usgs['approval'])
    unqualified = rows.qualifier.isna()
    valid = np.isfinite(values) & approved & unqualified
    clean = rows.loc[valid, ['time']].assign(value=values[valid])
    groups = clean.groupby('time').value.agg(['min', 'max', 'size'])
    consistent = groups['min'].eq(groups['max'])
    grid = pd.date_range(cfg['splits']['train'][0], cfg['splits']['test'][1], inclusive='left', tz='UTC',
                         freq=f'{rules["grid_minutes"]}min')
    stage = groups.loc[consistent, 'min'].reindex(grid).to_numpy(dtype=np.float64)
    regime = pd.Index(grid.strftime('%Y-%m')).map(month_cadence).fillna(0).to_numpy(dtype=np.int16)
    embargo = grid.normalize().isin([stamp(day) for day in station.get('exclude_utc_days', [])])
    stage[embargo] = np.nan
    qa = dict(raw_rows=len(rows), approved=int(approved.sum()), nonfinite=int((~np.isfinite(values)).sum()),
              qualified=int((~unqualified).sum()), duplicate_rows=int(groups['size'].sub(1).sum()),
              conflicting_timestamps=int((~consistent).sum()), usable_fine_grid=int(np.isfinite(stage).sum()),
              clean_off_fine_grid=int((~groups.index.isin(grid)).sum()),
              cadence_months=cadence_records, station_id=station['id'], series_id=station['series'],
              unit=usgs['unit'], site_change_excluded_utc_days=station.get('exclude_utc_days', []),
              archive_vintage=dict(first=min(row['retrieved_utc'] for row in manifest),
                                   last=max(row['retrieved_utc'] for row in manifest)))
    return grid, stage, regime, qa


def window_mask(target_window, minimum, missing_limit):
    present = np.isfinite(target_window)
    width = missing_limit + 1
    gap = (~np.lib.stride_tricks.sliding_window_view(present, width, axis=1)).all(axis=2).any(axis=1)
    counts = present.sum(axis=1)
    return (counts >= minimum) & present[:, -1] & ~gap, counts


def cases(grid, stage, regime, cfg, name, labels):
    rules = cfg['windows']
    step = rules['grid_minutes']
    hourly = 60 // step
    lag = rules['history_hours'] * hourly
    horizon = rules['horizon_hours'] * hourly
    lo, hi = map(stamp, cfg['splits'][name])
    candidates = np.arange(lag, len(grid) - horizon, rules['issue_minutes'] // step)
    candidates = candidates[(grid[candidates] >= lo) & (grid[candidates + horizon] < hi)]
    if name == 'adapt':
        candidates = candidates[grid[candidates].hour == rules['adapt_hour_utc']]
    eligible = np.zeros(len(candidates), dtype=bool)
    outcomes = np.full(len(candidates), np.nan) if labels else None
    target_counts = np.zeros(len(candidates), dtype=np.int16)
    target_cadence = regime[candidates + 1]
    past = np.arange(-lag, 1, hourly)
    histories = stage[candidates[:, None] + past]
    has_history = np.isfinite(histories).all(axis=1)
    same_cadence = target_cadence == regime[candidates + horizon]
    for cadence in rules['candidate_native_minutes']:
        local = np.flatnonzero((target_cadence == cadence) & same_cadence & has_history)
        stride = cadence // step
        future = np.arange(stride, horizon + 1, stride)
        response = stage[candidates[local, None] + future]
        good, counts = window_mask(response, int(np.ceil(rules['fraction'] * len(future))),
                                   rules['max_missing_minutes'] // cadence)
        kept = local[good]
        eligible[kept] = True
        target_counts[kept] = counts[good]
        if labels:
            outcomes[kept] = np.nanmax(response[good], axis=1)
    offsets = candidates[eligible]
    ix = grid[offsets]
    if not ix.is_unique or not ix.is_monotonic_increasing or (grid[offsets + horizon] >= hi).any():
        raise ValueError(f'Split or issue ordering failure: {name}')
    if name == 'adapt' and (np.diff(offsets) < horizon).any():
        raise ValueError('Overlapping adaptation outcome windows')
    retained_histories = histories[eligible]
    retained_cadence = target_cadence[eligible]
    if labels:
        # Verify arbitrary windows using independent slices, including the endpoints.
        values = outcomes[eligible]
        for index in np.linspace(0, len(ix) - 1, min(47, len(ix)), dtype=int):
            offset = offsets[index]
            cadence = int(retained_cadence[index])
            stride = cadence // step
            expected_y = np.nanmax(stage[offset + stride:offset + horizon + 1:stride])
            expected_x = stage[offset - lag:offset + 1:hourly]
            if expected_y != values[index] or not np.array_equal(expected_x, retained_histories[index]):
                raise ValueError(f'Independent window check failed: {name}')
    partition = dict(issue=ix.asi8, history=retained_histories, calendar=calendar_features(ix),
                     cadence=retained_cadence, target_n=target_counts[eligible])
    if labels:
        partition['target'] = outcomes[eligible]
    by_year = pd.Series(ix.year).value_counts().sort_index()
    by_cadence = pd.Series(partition['cadence']).value_counts().sort_index()
    stats = dict(scheduled_issues=len(candidates), complete_hourly_history=int(has_history.sum()), eligible=len(ix),
                 first=ix[0].isoformat() if len(ix) else None, last=ix[-1].isoformat() if len(ix) else None,
                 years={str(k): int(v) for k, v in by_year.items()},
                 cadences={str(k): int(v) for k, v in by_cadence.items()},
                 issue_sha256=sha256(ix.asi8.tobytes()).hexdigest())
    return partition, stats


def prepare(root, cfg, key):
    grid, stage, regimes, qa = build_stage(root, cfg, key)
    target = root / cfg['paths']['derived']
    target.mkdir(parents=True, exist_ok=True)
    parts, summary = {}, {}
    for name in cfg['splits']:
        parts[name], summary[name] = cases(grid, stage, regimes, cfg, name, labels=name != 'test')
    minimum = cfg['audit_min_cases'] | {'adapt': max(cfg['budgets'])}
    failures = {name: [summary[name]['eligible'], n] for name, n in minimum.items() if summary[name]['eligible'] < n}
    qa.update(splits=summary, station_key=key, reviewed_utc=utc_now(), audit_count_failures=failures,
              before_score_test_access='timestamps, quality masks, and eligible issue counts only; no targets computed')
    write_json(target / f'{key}_audit.json', qa)
    if failures:
        raise ValueError(f'Insufficient eligible cases: {failures}')

    ix = pd.to_datetime(parts['adapt']['issue'], utc=True)
    sample_records = []
    for seed in cfg['seeds']:
        choices = np.random.default_rng(seed).permutation(len(ix))[:max(cfg['budgets'])]
        for rank, position in enumerate(choices, start=1):
            sample_records.append(dict(seed=seed, draw_rank=rank, issue_utc=ix[position].isoformat(),
                                       **{f'budget_{n}': rank <= n for n in cfg['budgets']}))
    pd.DataFrame(sample_records).to_csv(target / 'adaptation_samples.csv', index=False)
    for name, part in parts.items():
        if name != 'test':
            np.savez_compressed(target / f'{name}.npz', **part)
    write_json(target / 'raw_hashes.json', raw_inventory(root, cfg, key))
    return qa
