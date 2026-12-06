"""Fit the temporal patch pilot, then score only after verifying its seal."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import platform
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch


ROOT = Path(__file__).resolve().parent
MAPS = ('fourier', 'hqcnn', 'no_cnot')
BRANCHES = ('raw', *MAPS)
PRIMARY = ('pool_hqcnn', 'pool_fourier')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def input_inventory(archive, circuit_path, config, settings):
    raw = archive / config['stations'][settings['station']]['raw']
    files = [ROOT / name for name in ('experiment.py', 'settings.json', 'protocol.md')]
    files += [archive / name for name in ('config.json', 'data.py', 'acquire.py',
                                         f'derived/{settings["station"]}_audit.json')]
    files += [circuit_path, *sorted(raw.glob('*.gz')), *sorted(raw.glob('*.json'))]
    return {path.as_posix().removeprefix(ROOT.parent.as_posix() + '/'): digest(path) for path in files}


def environment():
    return {'python': platform.python_version(), 'os': platform.platform(), 'device': 'cpu',
            'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'torch': torch.__version__, 'joblib': joblib.__version__}


def stage_features(hist, calendar, patch_hours):
    n = (hist.shape[1] - 1) // patch_hours
    if n * patch_hours + 1 != hist.shape[1] or patch_hours % 2:
        raise ValueError('History must divide into an integer number of even-duration patches')
    end = hist[:, -1]
    patches = np.lib.stride_tricks.sliding_window_view(hist, patch_hours + 1, axis=1)[:, ::patch_hours]
    patch_values = np.stack([patches[:, :, -1], patches[:, :, -1] - patches[:, :, 0],
                             patches[:, :, -1] - 2 * patches[:, :, patch_hours // 2] + patches[:, :, 0],
                             np.ptp(patches, axis=2)], axis=2)
    trends = [end - hist[:, -h-1] for h in (1, 3, 6, 12, 24, 48, 72)]
    maxima = [hist[:, -h-1:].max(axis=1) for h in (6, 12, 24, 48, 72)]
    return patch_values, np.column_stack((end, *trends, *maxima, calendar)), np.column_stack((end, calendar))


def mapping_parameters(seed, settings):
    rng = np.random.default_rng(seed)
    width = settings['circuit_angle_range_rad']
    return rng.uniform(-width, width, 16), rng.normal(scale=settings['fourier_frequency_scale'], size=(4, 4)), rng.uniform(-np.pi, np.pi, 4)


def transformed(x, map_name, parameters, circuit, batch):
    angles, frequencies, phases = parameters
    if map_name == 'fourier':
        phase = x @ frequencies.T + phases
        return np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    weights = torch.tensor(angles, dtype=torch.float64)
    with torch.inference_mode():
        outputs = [circuit.quantum_features(circuit.circuit(torch.from_numpy(chunk), weights,
                                                            use_cnot=map_name == 'hqcnn')).numpy()
                   for chunk in np.array_split(x, max(1, int(np.ceil(len(x) / batch))))]
    return np.concatenate(outputs)


def patch_design(patches, calendar, state, family, seed, settings, circuit):
    scaled = np.tanh((patches - state['center']) / state['spread'])
    basic = np.column_stack((scaled.reshape(len(patches), -1), calendar))
    if family == 'raw':
        return basic
    q = transformed(scaled.reshape(-1, scaled.shape[-1]), family, mapping_parameters(seed, settings),
                    circuit, settings['inference_batch_patches'])
    return np.column_stack((basic, q.reshape(len(patches), -1)))


def probability(model, x):
    return model.predict_proba(x)[:, 1]


def calibrate(p, y, settings):
    eps = settings['probability_floor']
    x = logit(np.clip(p, eps, 1 - eps))
    def objective(params):
        z = x * params[0] + params[1]
        residual = expit(z) - y
        return np.mean(np.logaddexp(0, z) - y*z), np.array([np.mean(residual*x), np.mean(residual)])
    limit = settings['calibration_intercept_abs_max']
    fit = minimize(objective, [1.0, 0.0], jac=True, method='L-BFGS-B',
                   bounds=[(0, settings['calibration_slope_max']), (-limit, limit)])
    if not fit.success:
        raise RuntimeError(f'Calibration failed: {fit.message}')
    return fit.x.tolist()


def calibrated(model, x, coefficients, settings):
    eps = settings['probability_floor']
    raw = probability(model, x)
    return np.clip(expit(coefficients[0] * logit(np.clip(raw, eps, 1 - eps)) + coefficients[1]), eps, 1-eps)


def choose(x, labels, candidates, factory, settings):
    records = []
    models = []
    for option in candidates:
        fit = factory(option).fit(x[0], labels[0])
        loss = np.mean((probability(fit, x[1]) - labels[1])**2)
        records.append({'option': option, 'selection_brier': float(loss)})
        models.append(fit)
    best = min(range(len(records)), key=lambda i: records[i]['selection_brier'])
    model = models[best]
    return model, {'selected': records[best]['option'], 'grid': records,
                   'calibration': calibrate(probability(model, x[2]), labels[2], settings)}


def branches(state, part, settings, circuit):
    calendar = part['calendar']
    patches, trees, persistence = stage_features(part['history'], calendar, settings['patch_hours'])
    pred = {}
    for name, x in [('stage_logit', persistence), ('anchor', trees)]:
        pred[name] = calibrated(state['models'][name], x, state['choices'][name]['calibration'], settings)
    for name in BRANCHES:
        seeds = [None] if name == 'raw' else settings['map_seeds']
        seed_predictions = []
        for seed in seeds:
            key = name if seed is None else f'{name}_{seed}'
            x = patch_design(patches, calendar, state, name, seed, settings, circuit)
            values = calibrated(state['models'][key], x, state['choices'][key]['calibration'], settings)
            seed_predictions.append(values)
            if seed is not None:
                pred[key] = values
        pred[name] = np.mean(seed_predictions, axis=0)
        w = settings['anchor_weight']
        pred[f'pool_{name}'] = w * pred['anchor'] + (1-w) * pred[name]
    return pred


def chosen_threshold(probabilities, fraction):
    values = np.sort(probabilities)[::-1]
    allowed = int(np.floor(len(values) * fraction))
    if allowed >= len(values):
        raise ValueError('Review fraction must be below one')
    return float(np.nextafter(values[allowed], np.inf))


def fit(out, module, grid, stage, regimes, archive_cfg, settings, circuit, files):
    write(out / 'prefit.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                                'environment': environment()})
    development = ('train', 'select', 'calibrate')
    parts = [module.cases(grid, stage, regimes, archive_cfg, name, labels=True)[0] for name in development]
    labels = [(part['target'] >= settings['threshold_ft']).astype(int) for part in parts]
    if any(len(np.unique(y)) != 2 for y in labels):
        raise ValueError('Every development partition needs observed positives and negatives')
    features = [stage_features(part['history'], part['calendar'], settings['patch_hours']) for part in parts]
    patch_train = features[0][0].reshape(-1, 4)
    q25, center, q75 = np.quantile(patch_train, [0.25, 0.5, 0.75], axis=0)
    state = {'center': center, 'spread': np.maximum(q75 - q25, settings['scale_floor_ft']),
             'models': {}, 'choices': {}}
    def save(key, x, grid_options, factory):
        state['models'][key], state['choices'][key] = choose(x, labels, grid_options, factory, settings)
    def logistic(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=settings['head_iterations']))
    def tree(n):
        return HistGradientBoostingClassifier(max_leaf_nodes=n, max_iter=settings['tree_iterations'],
                                              learning_rate=settings['tree_rate'], min_samples_leaf=settings['tree_min_leaf'],
                                              l2_regularization=settings['tree_l2'], early_stopping=False,
                                              random_state=settings['map_seeds'][0])
    save('stage_logit', [item[2] for item in features], settings['head_c'], logistic)
    save('anchor', [item[1] for item in features], settings['tree_leaves'], tree)
    for family in BRANCHES:
        for seed in [None] if family == 'raw' else settings['map_seeds']:
            x = [patch_design(item[0], part['calendar'], state, family, seed, settings, circuit)
                 for item, part in zip(features, parts)]
            save(family if seed is None else f'{family}_{seed}', x, settings['head_c'], logistic)
    calibration = branches(state, parts[-1], settings, circuit)
    below = parts[-1]['history'][:, -1] < settings['threshold_ft']
    keys = ['stage_logit', 'anchor', 'pool_raw', 'pool_fourier', 'pool_hqcnn']
    state['alerts'] = {key: chosen_threshold(calibration[key][below], settings['alert_budget']) for key in keys}
    quantity = {key: {'issues': len(y), 'positives': int(y.sum())} for key, y in zip(development, labels)}
    joblib.dump(state, out / 'models.joblib', compress=3)
    write(out / 'fit.json', {'partitions': quantity, 'models': state['choices'], 'alert_cutoffs': state['alerts'],
                             'calibration_below_count': int(below.sum()),
                             'calibration_flags': {key: int(np.sum(calibration[key][below] >= value))
                                                   for key, value in state['alerts'].items()},
                             'circuit_check': circuit.verify_circuit()})
    write(out / 'seal.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                              'fit': {name: digest(out / name) for name in ('models.joblib', 'fit.json', 'prefit.json')}})


def metric(y, p):
    return dict(brier=float(np.mean((p-y)**2)), log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
                average_precision=float(average_precision_score(y, p)) if np.any(y) else None,
                mean_probability=float(np.mean(p)))


def paired(y, p, q, dates, n_days, settings):
    delta = (p-y)**2 - (q-y)**2
    counts = np.bincount(dates, minlength=n_days)
    sums = np.bincount(dates, weights=delta, minlength=n_days)
    elapsed = np.arange(n_days)
    intervals = {}
    for size in settings['resample_days']:
        rng = np.random.default_rng(settings['resample_seed'])
        starts = rng.integers(0, n_days-size+1, size=(settings['resample_draws'], int(np.ceil(n_days/size))))
        samples = starts[:, elapsed // size] + elapsed % size
        values = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        intervals[str(size)] = np.quantile(values, [0.025, 0.975]).tolist()
    return {'difference': float(delta.mean()), 'intervals': intervals, 'issues': len(y)}


def audit_alerts(settings, grid, stage, regimes, archive_cfg, ix, below, y, predictions, cutoffs):
    level = settings['threshold_ft']
    at_stage = stage >= level
    dates = np.flatnonzero(at_stage & np.r_[False, np.isfinite(stage[:-1]) & ~at_stage[:-1]])
    start = pd.Timestamp(archive_cfg['splits']['test'][0], tz='UTC')
    quiet = settings['episode_quiet_hours'] * 60 // archive_cfg['windows']['grid_minutes']
    ahead = archive_cfg['windows']['horizon_hours']
    bins = []
    alerts = {name: (predictions[name] >= cutoff) & below for name, cutoff in cutoffs.items()}
    for pos in dates:
        if pos < quiet or grid[pos] - pd.Timedelta(hours=settings['episode_quiet_hours']) < start:
            continue
        recent = slice(pos-quiet, pos)
        if not np.isfinite(stage[recent]).all() or at_stage[recent].any():
            continue
        if not (regimes[pos-quiet:pos+1] == archive_cfg['windows']['grid_minutes']).all():
            continue
        on = grid[pos]
        valid = below & (ix >= on-pd.Timedelta(hours=ahead)) & (ix < on)
        if not valid.any():
            continue
        row = {'crossed_utc': on.isoformat(), 'first_stage_ft': float(stage[pos]), 'eligible_issues': int(valid.sum())}
        for name, flagged in alerts.items():
            hits = ix[flagged & valid]
            row[name] = (on-hits[0]).total_seconds()/3600 if len(hits) else None
        bins.append(row)
    report = {name: {'cutoff': cutoffs[name], 'flagged': int(flagged.sum()), 'true_flags': int((flagged & (y == 1)).sum()),
                     'false_flags': int((flagged & (y == 0)).sum()), 'pre_crossing_detections': sum(row[name] is not None for row in bins)}
              for name, flagged in alerts.items()}
    return report, bins


def score(out, output, module, grid, stage, regimes, archive, archive_cfg, settings, circuit, files):
    seal = read(out / 'seal.json')
    if files != seal['files'] or any(digest(out / name) != expected for name, expected in seal['fit'].items()):
        raise ValueError('Prescore integrity check failed')
    checked_utc = datetime.now(timezone.utc).isoformat()
    state = joblib.load(out / 'models.joblib')
    part, audit = module.cases(grid, stage, regimes, archive_cfg, 'test', labels=True)
    prior = read(archive / 'derived' / f'{settings["station"]}_audit.json')['splits']['test']
    if audit['issue_sha256'] != prior['issue_sha256']:
        raise ValueError('Test issue index differs from the archived Candidate B audit')
    ix = pd.to_datetime(part['issue'], utc=True)
    start, end = [pd.Timestamp(value, tz='UTC') for value in archive_cfg['splits']['test']]
    days = (ix.normalize()-start).days.to_numpy()
    n_days = (end-start).days
    y = (part['target'] >= settings['threshold_ft']).astype(int)
    below = part['history'][:, -1] < settings['threshold_ft']
    pred = branches(state, part, settings, circuit)
    positions = grid.get_indexer(ix)
    step = 60 // archive_cfg['windows']['grid_minutes']
    offsets = np.arange(-archive_cfg['windows']['history_hours'], 1) * step
    histories = stage[positions[:, None] - settings['lag_hours']*step + offsets]
    lag_ok = np.isfinite(histories).all(axis=1)
    lagged = branches(state, {'history': histories[lag_ok], 'calendar': part['calendar'][lag_ok]}, settings, circuit)
    basenames = ['stage_logit', 'anchor', *BRANCHES, *(f'pool_{name}' for name in BRANCHES)]
    cohorts = {'hourly': np.ones(len(y), dtype=bool), 'below_stage': below,
               'daily': ix.hour.to_numpy() == settings['daily_hour_utc'], 'lag_common_nominal': lag_ok}
    by_cohort = {}
    for name, mask in cohorts.items():
        by_cohort[name] = {'issues': int(mask.sum()), 'positives': int(y[mask].sum()),
                           'scores': {key: metric(y[mask], pred[key][mask]) for key in basenames}}
    by_cohort['lag_common_delayed'] = {'issues': int(lag_ok.sum()), 'positives': int(y[lag_ok].sum()),
                                        'scores': {key: metric(y[lag_ok], lagged[key]) for key in basenames}}
    contrasts = {'primary': PRIMARY, 'fourier_pool_vs_anchor': ('pool_fourier', 'anchor'),
                 'hqcnn_pool_vs_anchor': ('pool_hqcnn', 'anchor'), 'hqcnn_vs_no_cnot_pool': ('pool_hqcnn', 'pool_no_cnot'),
                 'hqcnn_vs_raw_pool': ('pool_hqcnn', 'pool_raw'), 'hqcnn_vs_fourier_patch': ('hqcnn', 'fourier')}
    effects = {key: paired(y, pred[a], pred[b], days, n_days, settings) for key, (a, b) in contrasts.items()}
    a, b = PRIMARY
    sensitivity = {name: paired(y[mask], pred[a][mask], pred[b][mask], days[mask], n_days, settings)
                   for name, mask in cohorts.items() if name != 'hourly'}
    sensitivity['lag_common_delayed'] = paired(y[lag_ok], lagged[a], lagged[b], days[lag_ok], n_days, settings)
    by_seed = {}
    for seed in settings['map_seeds']:
        w = settings['anchor_weight']
        by_seed[str(seed)] = paired(y, w*pred['anchor']+(1-w)*pred[f'hqcnn_{seed}'],
                                    w*pred['anchor']+(1-w)*pred[f'fourier_{seed}'], days, n_days, settings)
    years = ix.year.to_numpy()
    by_year = {str(year): {'issues': int((years == year).sum()), 'positives': int(y[years == year].sum()),
                           'scores': {key: metric(y[years == year], pred[key][years == year]) for key in basenames}}
               for year in np.unique(years)}
    bins = np.asarray(settings['report_bins'])
    reliability = {}
    for name in ('anchor', *PRIMARY):
        p = pred[name]
        cell = np.searchsorted(bins[1:-1], p, side='right')
        reliability[name] = [{'lo': float(bins[i]), 'hi': float(bins[i+1]), 'n': int(mask.sum()),
                              'p': float(p[mask].mean()), 'observed': float(y[mask].mean())}
                             for i in range(len(bins)-1) if (mask := cell == i).any()]
    alerts, episodes = audit_alerts(settings, grid, stage, regimes, archive_cfg, ix, below, y, pred, state['alerts'])
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'predictions.npz', issue=part['issue'], day=days, y=y, target=part['target'],
                        current=part['history'][:, -1], n_days=n_days, lag_eligible=lag_ok,
                        **pred, **{f'lag_{name}': p for name, p in lagged.items()})
    write(output / 'scores.json', {'test_audit': audit, 'cohorts': by_cohort, 'contrasts': effects, 'by_year': by_year,
                                   'primary_sensitivity': sensitivity, 'primary_by_map_seed': by_seed,
                                   'reliability': reliability, 'alerts': alerts, 'episodes': episodes})
    write(output / 'score_access.json', {'seal_checked_utc': checked_utc, 'seal_sha256': digest(out / 'seal.json'),
                                         'issues': audit['eligible'], 'issue_sha256': audit['issue_sha256']})
    print(json.dumps({'primary': effects['primary'], 'episodes': len(episodes), 'fit': str(out)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'score'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    settings = read(ROOT / 'settings.json')
    archive = (ROOT / settings['inputs']['archive']).resolve()
    circuit_path = (ROOT / settings['inputs']['circuit']).resolve()
    sys.path.insert(0, str(archive))
    import data as module
    spec = importlib.util.spec_from_file_location('pinned_feature_maps', circuit_path)
    circuit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(circuit)
    config = read(archive / 'config.json')
    config['splits'].update(settings['development'])
    files = input_inventory(archive, circuit_path, config, settings)
    torch.set_num_threads(settings['threads'])
    with threadpool_limits(limits=settings['threads']):
        grid, stage, regimes, _ = module.build_stage(archive, config, settings['station'])
        if args.phase == 'fit':
            args.run.mkdir(parents=True, exist_ok=False)
            fit(args.run, module, grid, stage, regimes, config, settings, circuit, files)
        else:
            if args.results is None or args.results.exists():
                raise ValueError('Score requires a new --results directory')
            score(args.run, args.results, module, grid, stage, regimes, archive, config, settings, circuit, files)


if __name__ == '__main__':
    main()
