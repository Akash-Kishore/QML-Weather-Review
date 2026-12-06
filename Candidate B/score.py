"""Score frozen forecasts and compute paired calendar-block intervals."""
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy import stats
import torch

from data import build_stage, cases, load_json, stamp, write_json
from model import GRUForecaster, bq_features, encode, forecast_nll, head_vector, jacobian_error, linear_head, np_parameters, tensors


def contrasts(cfg, choices):
    s = cfg['statistics']
    small, large = s['primary_budget'], s['reference_budget']
    quantum = f'BQ_{small}'
    c_small = f'{choices[str(small)]["family"]}_{small}'
    c_large = f'{choices[str(large)]["family"]}_{large}'
    return [('primary', quantum, c_small), ('quantum_vs_large', quantum, c_large),
            ('classical_vs_large', c_small, c_large), ('zero_vs_large', 'B0_0', c_large),
            ('quantum_vs_zero', quantum, 'B0_0')]


def blocks(cfg, issue, differences):
    spec = cfg['statistics']
    start, end = map(stamp, cfg['splits']['test'])
    n = (end - start).days
    days = np.asarray((pd.to_datetime(issue, utc=True).normalize() - start).days)
    counts = np.bincount(days, minlength=n)
    sums = np.stack([np.bincount(days, weights=column, minlength=n) for column in differences.T], axis=1)
    output = {}
    for width in (spec['primary_block_days'], *spec['sensitivity_days']):
        rng = np.random.default_rng(spec['seed'] + width)
        starts = rng.integers(0, n - width + 1, size=(spec['draws'], int(np.ceil(n / width))))
        day_indices = (starts[:, :, None] + np.arange(width)).reshape(spec['draws'], -1)[:, :n]
        denominator = counts[day_indices].sum(axis=1)
        if (denominator == 0).any():
            raise ValueError('An entire temporal resample had no eligible issues')
        samples = np.column_stack([sums[:, column][day_indices].sum(axis=1) / denominator
                                   for column in range(sums.shape[1])])
        output[width] = np.quantile(samples, [spec['alpha'] / 2, 1 - spec['alpha'] / 2], axis=0)
    return output


def score(root, cfg, frozen, destination, key):
    destination.mkdir(parents=True, exist_ok=True)
    grid, stage, regime, _ = build_stage(root, cfg, key)
    test, info = cases(grid, stage, regime, cfg, 'test', labels=True)
    audit = load_json(root / cfg['paths']['derived'] / f'{key}_audit.json')
    if info != audit['splits']['test']:
        raise ValueError('Test eligibility changed since the coverage audit')
    prep = load_json(frozen / 'preprocessing.json')
    nx, ny = prep['input_center_scale'], prep['output_center_scale']
    processed = tensors(test, nx, ny)
    truth = test['target']
    issues = pd.to_datetime(test['issue'], utc=True)
    basis = torch.from_numpy(np.load(frozen / 'basis.npy'))
    choices = load_json(frozen / 'comparator_choices.json')
    definitions = contrasts(cfg, choices)
    predicted, metrics, checks = {}, [], {}
    for seed in cfg['seeds']:
        selection = load_json(frozen / f'fit_{seed}.json')
        model = GRUForecaster('C1', seed)
        model.load_state_dict(torch.load(frozen / f'base_{seed}.pt', weights_only=True, map_location='cpu'))
        encoded = encode(model, processed, cfg['backend']['batch_inference'])
        base = head_vector(model)
        input_digest = sha256(encoded.numpy().tobytes()).hexdigest()
        max_jacobian, max_equivalence = 0., 0.
        by_head = {}
        with np.load(frozen / f'heads_{seed}.npz') as archive:
            if not np.array_equal(archive['B0_0'], base.numpy()):
                raise ValueError('B0 head differs from its shared base')
            for arm in archive.files:
                mode, budget = arm.split('_')
                raw = linear_head(encoded, torch.from_numpy(archive[arm]))
                max_jacobian = max(max_jacobian, jacobian_error(raw, truth, ny))
                if mode == 'BQ':
                    chosen = selection['validation'][arm]
                    settings = chosen['trials'][chosen['selected_index']]
                    v = torch.tensor(settings['fitted_values'], dtype=torch.float32)
                    update = settings['scale'] * base.square().mean().sqrt() * (basis @ bq_features(v))
                    generated = linear_head(encoded, base) + linear_head(encoded, update)
                    max_equivalence = max(max_equivalence, float((generated-raw).abs().max()))
                multiplier = selection['calibrations'][arm]['scale_multiplier']
                params = np_parameters(raw, ny)
                nll = forecast_nll(params, truth, multiplier)
                loc, scale, df = params.T
                scale = scale * multiplier
                half_width = scale * stats.t.ppf((1 + cfg['calibration']['central_coverage']) / 2, df)
                lower, upper = loc - half_width, loc + half_width
                pred = np.column_stack([loc, scale, df, lower, upper, nll])
                if not np.isfinite(pred).all() or (scale <= 0).any() or (df <= 2).any():
                    raise ValueError(f'Invalid distribution parameters: {seed}/{arm}')
                by_head[arm] = pred
                metrics.append(dict(seed=seed, arm=mode, budget=int(budget), issues=len(truth),
                                    nll=float(nll.mean()), mae_ft=float(np.mean(np.abs(loc-truth))),
                                    coverage80=float(np.mean((truth >= lower) & (truth <= upper))),
                                    width80_ft=float(np.mean(upper-lower)), calibration_scale=multiplier))
        if max_jacobian > cfg['tolerances']['jacobian_abs'] or max_equivalence > cfg['tolerances']['equivalence_raw_abs']:
            raise ValueError(f'Score invariant failure for seed {seed}: {max_jacobian}, {max_equivalence}')
        checks[str(seed)] = dict(shared_encoded_input_sha256=input_digest, nll_jacobian_max_abs=max_jacobian,
                                 generated_materialized_max_abs=max_equivalence, all_arms_use_same_issue_index=True)
        predicted[seed] = {arm: values[:, -1] for arm, values in by_head.items()}
        np.savez_compressed(destination / f'predictions_{seed}.npz', issue_utc_ns=issues.asi8,
                            target_ft=truth, target_n=test['target_n'], cadence_minutes=test['cadence'],
                            columns=np.array(['location_ft', 'scale_ft', 'df', 'lower80_ft', 'upper80_ft', 'nll_nats']),
                            **by_head)
        print(f'Scored {len(truth)} shared issues for seed {seed}', flush=True)
    results = pd.DataFrame(metrics)
    results.to_csv(destination / 'seed_scores.csv', index=False)
    overall = results.groupby(['arm', 'budget'], sort=False)[['nll', 'mae_ft', 'coverage80', 'width80_ft']].mean()
    overall.to_csv(destination / 'mean_scores.csv')
    per_seed = [np.column_stack([predicted[s][a] - predicted[s][b] for s in cfg['seeds']]) for _, a, b in definitions]
    differences = np.column_stack([item.mean(axis=1) for item in per_seed])
    intervals = blocks(cfg, issues.asi8, differences)
    draws = cfg['statistics']['draws']
    comparisons = []
    for index, (name, a, b) in enumerate(definitions):
        comparisons.append(dict(name=name, left=a, right=b, mean_delta_nats=float(differences[:, index].mean()),
                                per_seed_nats=dict(zip(map(str, cfg['seeds']), per_seed[index].mean(axis=0).tolist())),
                                intervals={str(k): v[:, index].tolist() for k, v in intervals.items()}))
    primary = comparisons[0]
    bounds = primary['intervals'][str(cfg['statistics']['primary_block_days'])]
    interpretation = 'BQ' if bounds[1] < 0 else 'classical' if bounds[0] > 0 else 'inconclusive'
    write_json(destination / 'contrasts.json', dict(issues=len(truth), draws=draws, comparator_choices=choices,
               primary_interpretation=interpretation, contrasts=comparisons))
    write_json(destination / 'score_checks.json', dict(test=info, float_checks=checks))
