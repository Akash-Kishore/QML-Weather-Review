"""Build the episode dataset and an auditable eligibility record from pinned sources."""
from dataclasses import dataclass
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from acquire import CFG, ROOT, digest, write_json
import json


RAW = ROOT / 'data' / 'raw'
HOUR = pd.Timedelta(hours=1)
EMPTY_UTC = pd.DatetimeIndex([], tz='UTC')
SIGNATURES = ('underforecast', 'overforecast', 'false_guidance_signal')
PATCH_HOURS = np.arange(-72, 49, 6)


def utc(value):
    return pd.Timestamp(value, tz='UTC')


def stamp(value):
    return value.isoformat() if pd.notna(value) else None


def number(value):
    return float(value) if np.isfinite(value) else None


def pinned_manifest(raw):
    manifest = json.loads((raw / 'provenance.json').read_text(encoding='utf-8'))
    if manifest['settings_sha256'] != digest((ROOT / 'settings.json').read_bytes()):
        raise ValueError('Settings differ from the acquired data manifest')
    for entry in manifest['requests']:
        if 'path' in entry:
            snapshot = raw / entry['path']
            if entry['kind'] == 'official_event_report' and not snapshot.exists():
                continue  # Linked source context is outside the numerical inputs.
            compressed = snapshot.read_bytes()
            if digest(compressed) != entry['gzip_sha256'] or digest(gzip.decompress(compressed)) != entry['sha256']:
                raise ValueError(f'Pinned source changed: {entry["path"]}')
    return manifest


def stage(path):
    rows = pd.read_csv(path, usecols=['time', 'value', 'unit_of_measure', 'approval_status', 'qualifier'])
    good = rows[rows['approval_status'].eq('Approved') & rows['unit_of_measure'].eq('ft') & rows['qualifier'].isna()].copy()
    good['time'] = pd.to_datetime(good['time'], utc=True, format='mixed')
    good['value'] = pd.to_numeric(good['value'], errors='coerce')
    good = good[np.isfinite(good['value'])]
    group = good.groupby('time')['value']
    clean = group.first()[group.nunique().eq(1)]
    return clean.sort_index(), {'rows': len(rows), 'accepted': len(clean), 'nonblank_qualifier': int(rows['qualifier'].notna().sum()),
                               'not_approved': int(rows['approval_status'].ne('Approved').sum()),
                               'conflicting_points': int(group.nunique().gt(1).sum())}


def forecasts(path, station, observed):
    data = pd.read_csv(path).rename(columns={'issued[UTC]': 'issued', 'forecast_valid[UTC]': 'valid',
                                          'forecast_valid': 'valid', 'primary_value': 'forecast_ft'})
    samples = data[data['station'].eq(station) & data['primaryname'].str.lower().eq('stage') & data['primaryunits'].eq('ft')].copy()
    for key in ('issued', 'valid'):
        samples[key] = pd.to_datetime(samples[key], utc=True, format='mixed', errors='coerce')
    samples['forecast_ft'] = pd.to_numeric(samples['forecast_ft'], errors='coerce')
    samples = samples.dropna(subset=['issued', 'valid', 'forecast_ft'])
    samples = samples[np.isfinite(samples['forecast_ft'])]
    group = samples.groupby(['issued', 'valid'])['forecast_ft']
    distinct = group.nunique()
    rows = group.first()[distinct.eq(1)].reset_index()
    rows['lead_h'] = (rows['valid'] - rows['issued']) / HOUR
    rows = rows[rows['lead_h'].between(*CFG['forecast_lead_hours'])].copy()
    nearest = observed.index.get_indexer(pd.DatetimeIndex(rows['valid']), method='nearest',
                                         tolerance=pd.Timedelta(minutes=CFG['match_observation_minutes']))
    rows['observed_ft'] = observed.reindex(pd.DatetimeIndex(rows['valid']), method='nearest',
                                            tolerance=pd.Timedelta(minutes=CFG['match_observation_minutes'])).to_numpy()
    times = observed.index.to_series().reset_index(drop=True).reindex(nearest).reset_index(drop=True)
    rows['observation_time'] = times.array
    rows['under_error_ft'] = rows['observed_ft'] - rows['forecast_ft']
    rows.insert(0, 'site', station)
    return rows, {'rows': len(data), 'distinct_issues': int(samples['issued'].nunique()), 'conflicting_pairs': int(distinct.gt(1).sum()),
                  'target_lead_rows': len(rows), 'matched_target_lead_rows': int(rows['observed_ft'].notna().sum())}


def hours_between(start, stop):
    return pd.date_range(start.floor('h'), stop.ceil('h'), freq='h', inclusive='left')


def hourly(obs):
    return obs.groupby(obs.index.floor('h')).last()


def absent_runs(hour_stage, start, stop):
    grid = hours_between(start, stop)
    present = hour_stage.reindex(grid).notna().to_numpy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, ~present, False]))
    gaps = [(int(end - begin), grid[begin], grid[end - 1] + HOUR) for begin, end in boundaries.reshape(-1, 2)]
    return float(present.mean()), gaps


def blocks(index, gap):
    index = index.unique().sort_values()
    if not len(index):
        return []
    splits = np.flatnonzero(np.diff(index.asi8) > gap.value) + 1
    return [(group[0], group[-1]) for group in np.split(index, splits)]


def context(obs, upstream, anchor, threshold):
    sample_at = anchor.floor('h') + PATCH_HOURS * HOUR
    up_median = upstream.loc[anchor - 168 * HOUR:anchor - 1 * HOUR].median()
    local_median = obs.loc[anchor - 168 * HOUR:anchor - 1 * HOUR].median()
    local_points = obs.reindex(sample_at, method='pad', tolerance=HOUR).to_numpy()
    upstream_points = upstream.reindex(sample_at, method='pad', tolerance=HOUR).to_numpy()
    levels = np.column_stack([local_points / threshold - 1, (upstream_points - up_median) / threshold])
    last = np.column_stack([obs.reindex(sample_at - 6 * HOUR, method='pad', tolerance=HOUR).to_numpy(),
                            upstream.reindex(sample_at - 6 * HOUR, method='pad', tolerance=HOUR).to_numpy()])
    delta = (np.column_stack([local_points, upstream_points]) - last) / threshold
    tensor = np.column_stack([levels, delta])
    max_rises = []
    for reach in (obs, upstream):
        grid = pd.date_range(sample_at[0], sample_at[-1], freq='h')
        running = reach.reindex(grid.union(grid - 12 * HOUR), method='pad', tolerance=HOUR)
        diff = running.reindex(grid).to_numpy() - running.reindex(grid - 12 * HOUR).to_numpy()
        if np.isfinite(diff).mean() >= 0.90:
            i = np.nanargmax(diff)
            max_rises.append((grid[i], float(diff[i])))
        else:
            max_rises.append((pd.NaT, np.nan))
    lag = (max_rises[0][0] - max_rises[1][0]) / HOUR
    return tensor, {
        'local_antecedent_median_7d_ft': number(local_median), 'upstream_antecedent_median_7d_ft': number(up_median),
        'local_max_12h_rise_ft_and_end': [number(max_rises[0][1]), stamp(max_rises[0][0])],
        'upstream_max_12h_rise_ft_and_end': [number(max_rises[1][1]), stamp(max_rises[1][0])],
        'upstream_rise_precedes_local': bool(6 <= lag <= 48 and all(r[1] >= 0.5 for r in max_rises)),
        'rise_end_lag_hours': number(lag), 'local_sampled_fraction': float(np.isfinite(tensor[:, [0, 2]]).all(axis=1).mean()),
        'upstream_sampled_fraction': float(np.isfinite(tensor[:, [1, 3]]).all(axis=1).mean()),
    }


@dataclass
class Season:
    site: str
    year: int
    info: dict
    obs: pd.Series
    upstream: pd.Series
    guidance: pd.DataFrame
    hours: pd.Series
    fixed_studies: dict

    def record(self, start, stop, quiet, season_start, season_end):
        cfg = self.info
        threshold = cfg['minor_ft']
        event_id = f'{self.site}-{start:%Y%m%dT%H%M}-{ "quiet" if quiet else "active"}'
        annual = self.guidance
        window_start, window_stop = (start - 84 * HOUR, stop + 84 * HOUR) if quiet else (start - 24 * HOUR, stop + 24 * HOUR)
        evaluation_start, evaluation_end = start - 24 * HOUR, stop + 24 * HOUR
        local_window = self.obs.loc[window_start:window_stop]
        observed_flood = local_window[local_window.ge(threshold)]
        onset = observed_flood.index.min()
        coverage, gaps = absent_runs(self.hours, window_start, window_stop)
        event_forecasts = annual[annual['valid'].between(evaluation_start, evaluation_end)].copy()
        event_forecasts.insert(0, 'event_id', event_id)
        issue_count = event_forecasts.loc[event_forecasts['observed_ft'].notna(), 'issued'].nunique()
        tags = {}
        margin = threshold * CFG['error_threshold_fraction_of_minor']
        errors = event_forecasts['under_error_ft']
        for tag, sign in [('underforecast', 1), ('overforecast', -1)]:
            select = event_forecasts[sign * errors >= margin]
            if select['issued'].nunique() >= CFG['minimum_point_pairs']:
                tags[tag] = {'paired_points': len(select), 'distinct_issues': int(select['issued'].nunique()),
                             'example_issue': stamp(select.iloc[0]['issued']), 'example_valid': stamp(select.iloc[0]['valid']),
                             'example_error_observed_minus_forecast_ft': float(select.iloc[0]['under_error_ft'])}
        max_gap = max((hours for hours, _, _ in gaps), default=0)
        forecast_above = event_forecasts[event_forecasts['forecast_ft'].ge(threshold) & event_forecasts['observed_ft'].notna()]
        false_signal = len(forecast_above) and observed_flood.empty and coverage >= 0.95 and max_gap <= 2
        if false_signal:
            tags['false_guidance_signal'] = {'paired_points': len(forecast_above), 'distinct_issues': int(forecast_above['issued'].nunique()),
                                              'example_issue': stamp(forecast_above.iloc[0]['issued']), 'example_valid': stamp(forecast_above.iloc[0]['valid']),
                                              'observed_max_ft': number(local_window.max())}
        tensor, attributes = context(self.obs, self.upstream, start, threshold)
        exclusions = []
        if start < season_start + 72 * HOUR or stop >= season_end - 72 * HOUR:
            exclusions.append('season_boundary')
        if min(attributes['local_sampled_fraction'], attributes['upstream_sampled_fraction'], coverage) < 0.90:
            exclusions.append('gage_coverage_below_90pct')
        if issue_count < CFG['minimum_point_pairs']:
            exclusions.append('insufficient_paired_guidance')
        if quiet and len(observed_flood):
            exclusions.append('quiet_has_observed_threshold_exceedance')
        if not quiet and observed_flood.empty and not false_signal:
            exclusions.append('unverified_guidance_only_episode')
        if cfg['role'] == 'regression':
            cohort = 'regression'
        elif cfg['role'] == 'development':
            cohort = 'library' if start < pd.Timestamp(CFG['development_end']) else 'temporal'
        else:
            cohort = 'coverage_only' if start < pd.Timestamp(CFG['holdout_start']) else 'geographic'
        onset_window_forecasts = forecast_above[forecast_above['valid'].between(onset, onset + 24 * HOUR)] if pd.notna(onset) else forecast_above.iloc[:0]
        report_ids = [name for name, report in CFG['reports'].items() if self.site in report['sites'] and
                      start.normalize() <= utc(report['end_inclusive']) and stop.normalize() >= utc(report['start'])]
        weather = [{'initialization': item['initialization'], 'valid_end': stamp(pd.Timestamp(item['initialization']) + 6 * HOUR),
                    'usage': 'archive probe only; not a quantitative rainfall comparison'}
                   for item in CFG['weather_samples'] if self.site == item['site'] and
                   start - 168 * HOUR <= pd.Timestamp(item['initialization']) <= stop + 168 * HOUR]
        if self.site in self.fixed_studies and pd.notna(onset):
            notes = self.fixed_studies[self.site]
        else:
            notes = None
        record = {
            'event_id': event_id, 'site': self.site, 'basin': cfg['basin'], 'cohort': cohort, 'season': self.year,
            'anchor_utc': stamp(start), 'last_active_utc': stamp(stop), 'verification_start_utc': stamp(window_start),
            'verification_end_utc': stamp(window_stop), 'kind': 'quiet' if quiet else ('observed_flood' if len(observed_flood)
                        else ('false_guidance' if false_signal else 'guidance_only_unverified')),
            'local_usgs_site': cfg['local'], 'upstream_usgs_site': cfg['upstream'], 'stage_units': 'ft', 'threshold_ft': threshold,
            'first_observed_exceedance_utc': stamp(onset), 'peak_observed_ft': number(local_window.max()),
            'peak_observed_utc': stamp(local_window.idxmax()) if len(local_window) else None,
            'local_coverage_fraction': coverage, 'largest_empty_hour_bins': max_gap,
            'archive_gaps_ge_3h': [[stamp(gap_start), stamp(gap_end), hours] for hours, gap_start, gap_end in gaps if hours >= 3],
            'forecast_archive': f'hml/{self.site}-{self.year}.csv.gz', 'forecast_version_key': 'station + archived issue UTC + valid UTC',
            'forecast_build_id': None, 'forecast_delivery_utc': None, 'paired_distinct_issues': int(issue_count),
            'first_archived_above_stage_issue_near_onset_utc': stamp(onset_window_forecasts['issued'].min()),
            'first_archived_above_stage_lead_near_onset_h': number((onset - onset_window_forecasts['issued'].min()) / HOUR),
            'paired_mean_observed_minus_forecast_ft': number(errors.mean()), 'paired_mae_ft': number(errors.abs().mean()),
            'paired_rows': int(errors.notna().sum()), 'observed_failure_signatures': tags, 'antecedent_and_upstream': attributes,
            'precipitation': weather, 'event_report_ids': report_ids, 'regression_context': notes,
            'cause_status': 'unresolved', 'warning_status': 'unverified', 'exclusions': exclusions,
        }
        return record, tensor, event_forecasts

    def build(self):
        if self.info['role'] == 'regression':
            start, end = utc('2024-06-15'), utc('2024-07-07')
        else:
            start, end = utc(f'{self.year}-{CFG["season_start"]}'), utc(f'{self.year}-{CFG["season_end_exclusive"]}')
        threshold = self.info['minor_ft']
        native = self.obs[self.obs.ge(threshold)].index
        predicted = pd.DatetimeIndex(self.guidance.loc[self.guidance['forecast_ft'].ge(threshold), 'valid'])
        active = blocks(native.union(predicted), CFG['episode_merge_hours'] * HOUR)
        active = [(begin, finish) for begin, finish in active if begin < end and finish >= start]
        events = [(a, b, False) for a, b in active]
        if self.info['role'] != 'regression':
            for month in (3, 6, 8, 10):
                anchor = utc(f'{self.year}-{month:02d}-15T12:00:00')
                separation = CFG['quiet_separation_hours'] * HOUR
                if not any(a - separation <= anchor <= b + separation for a, b in active):
                    events.append((anchor, anchor, True))
        return [self.record(a, b, quiet, start, end) for a, b, quiet in sorted(events)]


def group_storms(events):
    # Active floods use the active span and a regional separation. Quiet controls use their sampled context.
    # Keep known multi-crest storms together, but do not connect independent storms through quiet controls.
    active = [event for event in events if event['kind'] != 'quiet']
    quiet = [event for event in events if event['kind'] == 'quiet']
    groups = []
    for event in sorted(active, key=lambda e: (e['anchor_utc'], e['site'])):
        start, end = pd.Timestamp(event['anchor_utc']), pd.Timestamp(event['last_active_utc'])
        if groups and start <= groups[-1][1] + CFG['regional_storm_link_hours'] * HOUR:
            old_start, old_stop, members = groups[-1]
            groups[-1] = old_start, max(old_stop, end), [*members, event]
        else:
            groups.append((start, end, [event]))
    for start, _, members in groups:
        for event in members:
            event['storm_group'] = f'storm-{start:%Y%m%dT%H%M}'
    buffer = CFG['regional_storm_link_hours'] * HOUR / 2
    for event in quiet:
        start, end = pd.Timestamp(event['verification_start_utc']), pd.Timestamp(event['verification_end_utc'])
        linked = [members[0]['storm_group'] for first, last, members in groups if first - buffer <= end and last + buffer >= start]
        if linked:
            event['exclusions'].append('quiet_overlaps_regional_storm')
            event['storm_group'] = linked[0]
        else:
            event['storm_group'] = f'quiet-{pd.Timestamp(event["anchor_utc"]):%Y%m%dT%H%M}'


def build(out, raw=RAW):
    begin = perf_counter()
    manifest = pinned_manifest(raw)
    audit, episodes, tensors, guidance_rows = [], [], [], []
    for site, info in CFG['sites'].items():
        years = [2024] if info['role'] == 'regression' else range(info['first_year'], CFG['last_year'] + 1)
        nwps = json.loads(gzip.decompress((raw / f'noaa/{site}.json.gz').read_bytes()))
        if nwps['usgsId'] != info['local'] or nwps['flood']['categories']['minor']['stage'] != info['minor_ft']:
            raise ValueError(f'Threshold or gage mismatch at {site}')
        for year in years:
            local, local_counts = stage(raw / f'usgs/{info["local"]}-{year}.csv.gz')
            upstream, upstream_counts = stage(raw / f'usgs/{info["upstream"]}-{year}.csv.gz')
            guide, guide_counts = forecasts(raw / f'hml/{site}-{year}.csv.gz', site, local)
            start, end = (utc('2024-06-15'), utc('2024-07-07')) if info['role'] == 'regression' else (utc(f'{year}-03-01'), utc(f'{year}-11-01'))
            local_hours, up_hours = hourly(local), hourly(upstream)
            audit.append({'site': site, 'year': year, 'local_present_hour_fraction': absent_runs(local_hours, start, end)[0],
                          'upstream_present_hour_fraction': absent_runs(up_hours, start, end)[0],
                          **{f'local_{k}': v for k, v in local_counts.items()}, **{f'upstream_{k}': v for k, v in upstream_counts.items()},
                          **{f'hml_{k}': v for k, v in guide_counts.items()}})
            study = {'FODI4': 'Previously scored Fort Dodge replay. Observe archive and crest agreement only.'}
            for event, tensor, guide_rows in Season(site, year, info, local, upstream, guide, local_hours, study).build():
                episodes.append(event)
                tensors.append(tensor)
                guidance_rows.append(guide_rows)
    group_storms(episodes)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'events.json', episodes)
    pd.DataFrame(audit).to_csv(out / 'archive_coverage.csv', index=False)
    pd.concat(guidance_rows, ignore_index=True).to_csv(out / 'guidance_pairs.csv.gz', index=False,
               compression={'method': 'gzip', 'mtime': 0})
    paths = [entry['path'] for entry in manifest['requests'] if 'path' in entry]
    write_json(out / 'split_record.json', {
        'settings_sha256': manifest['settings_sha256'], 'protocol_sha256': digest((ROOT / 'protocol.md').read_bytes()),
        'source_manifest_sha256': digest((raw / 'provenance.json').read_bytes()), 'pinned_source_files': len(paths),
        'events': [{key: event[key] for key in ('event_id', 'cohort', 'storm_group', 'kind', 'exclusions')} for event in episodes],
    })
    np.savez_compressed(out / 'hydrographs.npz', event_ids=[event['event_id'] for event in episodes],
                        offsets_h=PATCH_HOURS, tensor=np.asarray(tensors))
    return episodes, np.asarray(tensors), perf_counter() - begin
