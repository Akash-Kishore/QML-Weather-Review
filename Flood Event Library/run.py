"""Rebuild the event library and offline results from the pinned snapshots."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
import torch

from library import CFG, RAW, ROOT, build, digest, write_json
from retrieve import run


def forecast_eligibility(events, path):
    eligible = [e for e in events if not e['exclusions'] and e['kind'] == 'observed_flood']
    splits = {
        'cedar_fit_2016_2018': [e for e in eligible if e['cohort'] == 'library' and e['season'] < 2019],
        'cedar_calibration_2019_2020': [e for e in eligible if e['cohort'] == 'library' and e['season'] >= 2019],
        'cedar_temporal_2021_2025': [e for e in eligible if e['cohort'] == 'temporal'],
        'wapsipinicon_test_2021_2025': [e for e in eligible if e['cohort'] == 'geographic' and e['site'] == 'DEWI4'],
        'little_sioux_stress_2021_2025': [e for e in eligible if e['cohort'] == 'geographic' and e['site'] == 'CRRI4'],
    }
    table = []
    for name, cohort in splits.items():
        groups = {e['storm_group'] for e in cohort}
        table.append({'split': name, 'gage_episodes': len(cohort), 'independent_positive_group_proxies': len(groups),
                      'event_ids': [e['event_id'] for e in cohort], 'group_ids': sorted(groups)})
    required = {'cedar_calibration_2019_2020': CFG['minimum_forecast_positive_calibration_groups'],
                'wapsipinicon_test_2021_2025': CFG['minimum_forecast_positive_test_groups']}
    gaps = [{'split': row['split'], 'observed': row['independent_positive_group_proxies'], 'minimum': required[row['split']]}
            for row in table if row['split'] in required and row['independent_positive_group_proxies'] < required[row['split']]]
    write_json(path, {
        'transfer_status': 'blocked_by_independent_event_count' if gaps else 'awaits_issue_time_and_representation_review',
        'eligibility_counts': table, 'failed_count_gates': gaps, 'candidate_scores_generated': False,
        'point_guidance_issue_time': 'Archived HML product issued timestamp', 'verified_downstream_receipt_time': False,
        'eligible_quiet_control_counts': dict(Counter(e['site'] for e in events if e['kind'] == 'quiet' and not e['exclusions'])),
        'possible_transfer_inputs': 'Archived, same-issue HML trajectories only if product-issue timing suffices for the intended use',
        'issue_time_features_used': [], 'live_cpu_latency_measured': False, 'offline_training_measured': False,
        'distillation_status': 'teacher advantage unestablished',
    })


def main(raw, data, out):
    begin = perf_counter()
    if (data / 'events.json').exists() or (out / 'rankings.json').exists():
        raise FileExistsError('Use new output directories to keep completed runs pinned')
    legacy = json.loads((ROOT / 'legacy_inputs.json').read_text(encoding='utf-8'))
    for relative_path, expected in legacy.items():
        if digest((ROOT.parent / relative_path).read_bytes()) != expected:
            raise ValueError(f'Prior archive dependency changed: {relative_path}')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CFG['threads'])
    with threadpool_limits(limits=CFG['threads']):
        events, x, build_time = build(data, raw)
        forecast_eligibility(events, out / 'forecast_eligibility.json')
        run(events, x, out, build_time)
    split = json.loads((data / 'split_record.json').read_text(encoding='utf-8'))
    scores = pd.read_csv(out / 'retrieval_metrics.csv')
    assert len(scores) and split['pinned_source_files']
    input_files = ('settings.json', 'protocol.md', 'legacy_inputs.json', 'acquire.py', 'library.py', 'retrieve.py', 'run.py')
    write_json(out / 'run_record.json', {
        'cpu_threads': CFG['threads'], 'offline_pipeline_wall_s': perf_counter() - begin,
        'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
        'scikit_learn': sklearn.__version__, 'torch': torch.__version__, 'device': 'CPU',
        'code_and_protocol_hashes': {name: digest((ROOT / name).read_bytes()) for name in input_files},
        'source_manifest_sha256': split['source_manifest_sha256'], 'seeds': CFG['map_seeds'],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'library')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    main(args.raw, args.data, args.results)
