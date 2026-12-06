"""Independently reconstruct scores and bootstrap from archived forecasts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose


def verify(root, frozen, original, replay):
    config = json.loads((root / 'settings.json').read_text())
    result = json.loads((original / 'scores.json').read_text())
    seal = json.loads((frozen / 'seal.json').read_text())
    for name, digest in seal['fit'].items():
        assert hashlib.sha256((frozen / name).read_bytes()).hexdigest() == digest
    assert (original / 'scores.json').read_bytes() == (replay / 'scores.json').read_bytes()
    with np.load(original / 'predictions.npz') as original_p, np.load(replay / 'predictions.npz') as replay_p:
        assert original_p.files == replay_p.files
        p = {key: original_p[key] for key in original_p.files}
        for key in p:
            assert np.array_equal(p[key], replay_p[key]), key
    y = p['target'] >= config['threshold_ft']
    assert np.array_equal(y, p['y'])
    assert np.all(np.diff(p['issue']) > 0)
    assert hashlib.sha256(p['issue'].tobytes()).hexdigest() == result['test_audit']['issue_sha256']
    expected = result['cohorts']['hourly']['scores']
    for name, info in expected.items():
        assert np.all((0 < p[name]) & (p[name] < 1))
        error = np.where(y, 1 - p[name], p[name])
        assert_allclose(np.dot(error, error) / len(y), info['brier'], atol=1e-15, rtol=0)
        assert_allclose(-np.log1p(-error).mean(), info['log_loss'], atol=1e-11, rtol=0)
    w = config['anchor_weight']
    for family in ('hqcnn', 'fourier', 'no_cnot'):
        average = sum(p[f'{family}_{seed}'] for seed in config['map_seeds']) / len(config['map_seeds'])
        assert_allclose(p[f'pool_{family}'], w*p['anchor'] + (1-w)*average, atol=1e-15, rtol=0)
    a, b = p['pool_hqcnn'], p['pool_fourier']
    d = (a-b) * (a+b-2*y.astype(int))
    assert_allclose(d.mean(), result['contrasts']['primary']['difference'], atol=1e-15, rtol=0)
    n = int(p['n_days'])
    boundaries = np.searchsorted(p['day'], np.arange(n+1))
    cumulative = np.r_[0.0, np.cumsum(d)][boundaries]
    for size in config['resample_days']:
        lengths = np.minimum(size, n - np.arange(0, n, size))
        rng = np.random.default_rng(config['resample_seed'])
        starts = rng.integers(0, n-size+1, size=(config['resample_draws'], len(lengths)))
        ends = starts + lengths
        means = np.sum(cumulative[ends] - cumulative[starts], axis=1) / np.sum(boundaries[ends] - boundaries[starts], axis=1)
        expected_ci = result['contrasts']['primary']['intervals'][str(size)]
        assert_allclose(np.quantile(means, [0.025, 0.975]), expected_ci, atol=1e-15, rtol=0)
    below = p['current'] < config['threshold_ft']
    assert int(below.sum()) == result['cohorts']['below_stage']['issues']
    assert int(y[below].sum()) == result['cohorts']['below_stage']['positives']
    for name, record in result['alerts'].items():
        alerted = below & (p[name] >= record['cutoff'])
        assert int((alerted & y).sum()) == record['true_flags']
        assert int((alerted & ~y).sum()) == record['false_flags']
    report = {'scoring_replay_arrays_equal': len(p), 'scoring_replay_json_equal': True,
              'independent_brier_and_log_loss_arms': len(expected), 'primary_block_lengths_verified': config['resample_days'],
              'forecasts': len(y), 'positive_forecasts': int(y.sum()), 'below_stage_alert_counts_checked': True}
    (original / 'verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    verify(Path(__file__).resolve().parent, Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
