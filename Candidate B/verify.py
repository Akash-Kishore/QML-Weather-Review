"""Independently recompute forecast scores and check the archived replay."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, stdtr
import torch

from data import load_json, write_json
from run import verify_seal


def nll_independent(y, location, sigma, df):
    residual = (y - location) / sigma
    return (gammaln(df / 2) - gammaln((df + 1) / 2) + np.log(sigma)
            + np.log(df * np.pi) / 2 + ((df + 1) / 2) * np.log1p(residual**2 / df))


def independent_bounds(delta, issues, cfg, width):
    s = cfg['statistics']
    start, end = cfg['splits']['test']
    calendar = pd.date_range(start, end, inclusive='left', tz='UTC', freq='D')
    day = pd.to_datetime(issues, utc=True).floor('D')
    frame = pd.Series(delta, index=day).groupby(level=0).agg(['sum', 'size'])
    daily_sum, daily_count = frame.reindex(calendar, fill_value=0).to_numpy().T
    n = len(calendar)
    sum_prefix = np.r_[0, np.cumsum(daily_sum)]
    count_prefix = np.r_[0, np.cumsum(daily_count)]
    full, last = divmod(n, width)
    lengths = np.full(full + bool(last), width, dtype=int)
    if last:
        lengths[-1] = last
    rng = np.random.default_rng(s['seed'] + width)
    output = []
    for _ in range(s['draws']):
        starts = rng.integers(0, n - width + 1, size=len(lengths))
        ends = starts + lengths
        output.append((sum_prefix[ends] - sum_prefix[starts]).sum()
                      / (count_prefix[ends] - count_prefix[starts]).sum())
    return np.quantile(output, [s['alpha'] / 2, 1 - s['alpha'] / 2])


def max_error(x, y):
    return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))


def verify(root, cfg):
    frozen, results, replay, derived = (root / cfg['paths'][name] for name in ('frozen', 'results', 'replay', 'derived'))
    seal = verify_seal(root, frozen)
    access = load_json(results / 'test_access.json')
    if access['opened_utc'] <= seal['sealed_utc']:
        raise ValueError('Test was opened before the seal')
    primary, *secondary = load_json(results / 'contrasts.json')['contrasts']
    reported = pd.read_csv(results / 'seed_scores.csv').set_index(['seed', 'arm', 'budget'])
    sample = pd.read_csv(derived / 'adaptation_samples.csv')
    all_delta = []
    original_nll_error, metrics_error, quantile_error, replay_error = 0., 0., 0., 0.
    used = {}
    for seed in cfg['seeds']:
        frame = sample[sample.seed == seed].sort_values('draw_rank')
        picked = pd.to_datetime(frame.issue_utc, utc=True)
        horizon = pd.Timedelta(hours=cfg['windows']['horizon_hours'])
        lower, upper = (pd.Timestamp(text, tz='UTC') for text in cfg['splits']['adapt'])
        if (picked < lower).any() or (picked + horizon >= upper).any() or not picked.is_unique:
            raise ValueError('Adapter sample falls outside its split or repeats an issue')
        if (picked.sort_values().diff().dropna() < horizon).any():
            raise ValueError('Selected adaptation outcome windows overlap')
        used[str(seed)] = {}
        selections = load_json(frozen / f'fit_{seed}.json')['validation']
        for budget in cfg['budgets']:
            prefix = frame[f'budget_{budget}'].to_numpy()
            if not np.array_equal(prefix, np.arange(len(frame)) < budget):
                raise ValueError('Nested budget flag is inconsistent')
            rs = np.random.default_rng(seed)
            count = min(cfg['adapter']['batch'], budget)
            draws = np.array([rs.choice(budget, count, replace=False) for _ in range(cfg['adapter']['updates'])])
            hashes = {selections[f'{model}_{budget}']['minibatches_sha256'] for model in ('B4', 'B8', 'BQ')}
            if hashes != {sha256(draws.tobytes()).hexdigest()} or len(np.unique(draws)) != budget:
                raise ValueError('Arm adaptation input mismatch or unused adaptation labels')
            used[str(seed)][str(budget)] = len(np.unique(draws))
        short = f'predictions_{seed}.npz'
        with np.load(results / short) as archived, np.load(replay / 'score' / short) as repeated:
            t = archived['issue_utc_ns']
            y = archived['target_ft']
            if seed == cfg['seeds'][0]:
                issues, targets = t.copy(), y.copy()
                test_lo, test_hi = (pd.Timestamp(text, tz='UTC') for text in cfg['splits']['test'])
                timestamps = pd.to_datetime(issues, utc=True)
                if not timestamps.is_unique or not timestamps.is_monotonic_increasing or timestamps.min() < test_lo or timestamps.max() + horizon >= test_hi:
                    raise ValueError('Test target window crosses its assigned boundary')
                if len(timestamps) != load_json(results / 'contrasts.json')['issues']:
                    raise ValueError('Unexpected primary cohort size')
            elif not np.array_equal(issues, t) or not np.array_equal(targets, y):
                raise ValueError('Seed issue or outcome mismatch')
            values = {}
            if archived.files != repeated.files:
                raise ValueError('Replayed archive fields differ')
            for field in archived.files:
                first, second = archived[field], repeated[field]
                if first.dtype.kind != 'f':
                    if not np.array_equal(first, second):
                        raise ValueError(f'Replay changed archive field {field}')
                    continue
                replay_error = max(replay_error, max_error(first, second))
                if field == 'target_ft':
                    continue
                loc, sigma, df, lo, hi, archived_nll = first.T
                nll = nll_independent(y, loc, sigma, df)
                values[field] = nll
                original_nll_error = max(original_nll_error, max_error(archived_nll, nll))
                tail = (1 - cfg['calibration']['central_coverage']) / 2
                quantile_error = max(quantile_error, max_error(stdtr(df, (lo-loc)/sigma), tail),
                                     max_error(stdtr(df, (hi-loc)/sigma), 1-tail))
                name, budget = field.split('_')
                archived_row = reported.loc[(seed, name, int(budget))]
                expected = [nll.mean(), np.mean(np.abs(loc-y)), np.mean((y >= lo) & (y <= hi)), np.mean(hi-lo)]
                metrics_error = max(metrics_error, max_error(expected, archived_row[['nll', 'mae_ft', 'coverage80', 'width80_ft']]))
            all_delta.append([values[row['left']] - values[row['right']] for row in (primary, *secondary)])
    all_delta = np.asarray(all_delta)
    effects_error, intervals_error = 0., 0.
    for pos, contrast in enumerate((primary, *secondary)):
        delta = all_delta[:, pos, :]
        effects_error = max(effects_error, max_error(delta.mean(), contrast['mean_delta_nats']),
                            max_error(delta.mean(axis=1), list(contrast['per_seed_nats'].values())))
        for block, interval in contrast['intervals'].items():
            new_interval = independent_bounds(delta.mean(axis=0), issues, cfg, int(block))
            intervals_error = max(intervals_error, max_error(new_interval, interval))

    first_seed = cfg['seeds'][0]
    fit_folder = replay / 'fit'
    ckpt = f'base_{first_seed}.pt'
    first = torch.load(frozen / ckpt, weights_only=True, map_location='cpu')
    second = torch.load(fit_folder / ckpt, weights_only=True, map_location='cpu')
    base_error = max(max_error(first[k].numpy(), second[k].numpy()) for k in first)
    with np.load(frozen / f'heads_{first_seed}.npz') as old, np.load(fit_folder / f'heads_{first_seed}.npz') as new:
        fit_head_error = max(max_error(old[k], new[k]) for k in old.files)
    original_fit = load_json(frozen / f'fit_{first_seed}.json')
    replay_fit = load_json(fit_folder / f'fit_{first_seed}.json')
    if original_fit != replay_fit:
        raise ValueError('Replayed seed changed validation trials, selections, or calibration')
    replay_comparison_agrees = ((results / 'contrasts.json').read_bytes() == (replay / 'score' / 'contrasts.json').read_bytes()
                                and (results / 'seed_scores.csv').read_bytes() == (replay / 'score' / 'seed_scores.csv').read_bytes())
    tol = cfg['tolerances']
    checks = dict(row_nll_max_abs=original_nll_error, reported_metrics_max_abs=metrics_error,
                  central_quantile_cdf_max_abs=quantile_error, paired_means_max_abs=effects_error,
                  block_intervals_max_abs=intervals_error, replay_seed=first_seed, replay_base_max_abs=base_error,
                  replay_heads_max_abs=fit_head_error, replay_selection_and_calibration_exact=True,
                  replay_predictions_max_abs=replay_error, replay_scores_and_contrasts_byte_equal=replay_comparison_agrees,
                  shared_labels_actually_used=used, numeric_tolerances=tol, test_access_after_freeze=True)
    checks['passed'] = (max(original_nll_error, metrics_error, effects_error, intervals_error) < tol['roundtrip_abs']
                        and quantile_error < tol['jacobian_abs'] and replay_comparison_agrees
                        and max(base_error, fit_head_error, replay_error) <= tol['replay_abs'])
    write_json(results / 'independent_verification.json', checks)
    if not checks['passed']:
        raise ValueError(f'Independent verification failed: {checks}')
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(verify(args.root, load_json(args.root / 'config.json')))
