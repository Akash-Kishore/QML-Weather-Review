"""Fit the shared GRU, matched adapter candidates and common calibration."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import load_json, write_json
from proposal_pilot import GRUForecaster, bq_features, forecast_nll, linear_head, nll_raw, np_parameters, ortho


def configure(cfg):
    settings = cfg['backend']
    if settings['device'] != 'cpu' or settings['float'] != 'float32':
        raise ValueError('The archived pilot model requires the configured CPU float32 backend')
    torch.set_num_threads(settings['intra_threads'])
    torch.set_num_interop_threads(settings['interop_threads'])
    torch.use_deterministic_algorithms(True)
    return threadpool_limits(limits=settings['blas_threads'])


def head_vector(model):
    return torch.cat((model.head.weight.detach().flatten(), model.head.bias.detach()))


def tensors(part, nx, ny):
    x = torch.as_tensor(((part['history'] - nx[0]) / nx[1])[:, :, None], dtype=torch.float32)
    c = torch.as_tensor(part['calendar'], dtype=torch.float32)
    y = torch.as_tensor((part['target'] - ny[0]) / ny[1], dtype=torch.float32)
    return x, c, y


def encode(model, tensors, batch):
    x, c, _ = tensors
    model.eval()
    with torch.no_grad():
        return torch.cat([model.encode(x[i:i+batch], c[i:i+batch]) for i in range(0, len(x), batch)])


def base_fit(cfg, seed, train):
    model = GRUForecaster('C1', seed)
    x, c, y = train
    s = cfg['base']
    batches = np.random.default_rng(seed).integers(0, len(y), size=(s['updates'], s['batch']))
    op = torch.optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=s['weight_decay'])
    print(f'Base fit {seed} started', flush=True)
    for row in batches:
        op.zero_grad(set_to_none=True)
        loss = nll_raw(model(x[row], c[row]), y[row]).mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite base train loss for seed {seed}')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), s['clip'])
        op.step()
    print(f'Base fit {seed} complete', flush=True)
    return model.eval(), sha256(batches.tobytes()).hexdigest()


def validation(raw, part, ny):
    return float(forecast_nll(np_parameters(raw, ny), part['target']).mean())


def adapter_fit(cfg, mode, seed, basis, base, data, batches, select, val, ny):
    s = cfg['adapter']
    rms = base.square().mean().sqrt()
    dimensions = {'B4': 4, 'B8': 8, 'BQ': 4}[mode]
    is_circuit = mode == 'BQ'
    coordinates = basis if is_circuit else basis[:, :dimensions]
    settings = [(scale, 0.) for scale in s['bq_scales']] if is_circuit else [(s['classical_scale'], ridge) for ridge in s['ridge_grid']]
    z, y = data
    development = []
    candidates = []
    for scale, ridge in settings:
        values = torch.zeros(dimensions)
        if is_circuit:
            values.uniform_(*s['angle_init'], generator=torch.Generator().manual_seed(seed))
        v = nn.Parameter(values)
        op = torch.optim.Adam([v], lr=s['lr'])
        for row in batches:
            op.zero_grad(set_to_none=True)
            coefficients = bq_features(v) if is_circuit else v
            head = base + scale * rms * (coordinates @ coefficients)
            loss = nll_raw(linear_head(z[row], head), y[row]).mean() + ridge * v.square().sum()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite adapter train loss for {mode}/{seed}')
            loss.backward()
            op.step()
        with torch.no_grad():
            coefficients = bq_features(v) if is_circuit else v
            update = scale * rms * (coordinates @ coefficients)
            head = base + update
            materialized = linear_head(select, head)
            item = dict(scale=scale, ridge=ridge, validation_nll=validation(materialized, val, ny),
                        fitted_values=v.detach().tolist())
            if is_circuit:
                generated = linear_head(select, base) + linear_head(select, update)
                b8_values = coefficients * (scale / s['classical_scale'])
                classical_head = base + s['classical_scale'] * rms * (basis @ b8_values)
                item.update(generated_materialized_max=float((generated-materialized).abs().max()),
                            b8_head_max=float((classical_head-head).abs().max()), readouts=coefficients.tolist())
                if max(item['generated_materialized_max'], item['b8_head_max']) > cfg['tolerances']['equivalence_raw_abs']:
                    raise ValueError('Generated/materialized or B8 representation check failed')
            development.append(item)
            candidates.append(head.detach().clone())
    selected = min(range(len(development)), key=lambda pos: development[pos]['validation_nll'])
    return candidates[selected], development, selected


def calibration(cfg, raw, truth, ny):
    par = np_parameters(raw, ny)
    s = cfg['calibration']
    fit = optimize.minimize_scalar(lambda log_k: forecast_nll(par, truth, np.exp(log_k)).mean(),
                                   bounds=s['log_bounds'], method='bounded', options={'xatol': s['xatol']})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError('Scale calibration failed')
    return dict(scale_multiplier=float(np.exp(fit.x)), calibration_nll=float(fit.fun))


def jacobian_error(raw, truth, ny):
    raw = raw.numpy().astype(np.float64)
    scale = 1e-4 + np.logaddexp(0, raw[:, 1])
    df = 2.1 + np.logaddexp(0, raw[:, 2])
    standardized = -stats.t.logpdf((truth - ny[0]) / ny[1], df, loc=raw[:, 0], scale=scale)
    return float(np.max(np.abs(standardized + np.log(ny[1]) - forecast_nll(np_parameters(raw, ny), truth))))


def fit(root, cfg, destination, seeds=None):
    destination.mkdir(parents=True, exist_ok=True)
    data = root / cfg['paths']['derived']
    parts = {}
    for name in ('train', 'adapt', 'select', 'calibrate'):
        with np.load(data / f'{name}.npz') as archive:
            parts[name] = {field: archive[field] for field in archive.files}
    nx = [float(parts['train']['history'].mean()), float(parts['train']['history'].std())]
    ny = [float(parts['train']['target'].mean()), float(parts['train']['target'].std())]
    if min(nx[1], ny[1]) <= 0:
        raise ValueError('Nonpositive train-only standardization scale')
    batches = cfg['backend']['batch_inference']
    preprocessed = {name: tensors(part, nx, ny) for name, part in parts.items()}
    samples = pd.read_csv(data / 'adaptation_samples.csv')
    adaptation_index = pd.Index(parts['adapt']['issue'])
    head_size = 99
    basis = ortho(head_size, 8, cfg['adapter']['basis_seed'])
    basis_error = float((basis.T @ basis - torch.eye(8)).abs().max())
    if basis_error > cfg['tolerances']['basis_abs']:
        raise ValueError('Shared basis failed orthonormality check')
    np.save(destination / 'basis.npy', basis.numpy())
    write_json(destination / 'preprocessing.json', dict(input_center_scale=nx, output_center_scale=ny,
                                                       basis_max_gram_error=basis_error, base_parameters=4707,
                                                       head_values=head_size))

    for seed in cfg['seeds'] if seeds is None else seeds:
        model, batch_hash = base_fit(cfg, seed, preprocessed['train'])
        torch.save(model.state_dict(), destination / f'base_{seed}.pt')
        base = head_vector(model)
        z = {name: encode(model, preprocessed[name], batches) for name in ('adapt', 'select', 'calibrate')}
        fixed = dict(B0_0=base.numpy())
        seed_rows = samples[samples.seed == seed].sort_values('draw_rank')
        positions = adaptation_index.get_indexer(pd.to_datetime(seed_rows.issue_utc, utc=True).array.asi8)
        if len(positions) != max(cfg['budgets']) or (positions < 0).any() or len(set(positions)) != len(positions):
            raise ValueError('Adapter sample membership, uniqueness, or budget check failed')
        for budget in cfg['budgets']:
            expected = np.arange(1, len(positions) + 1) <= budget
            if not np.array_equal(seed_rows[f'budget_{budget}'].to_numpy(), expected):
                raise ValueError('Adapter sample nesting check failed')
        development = dict(B0_0=dict(validation_nll=validation(linear_head(z['select'], base), parts['select'], ny)))
        for budget in cfg['budgets']:
            rows = positions[:budget]
            sz = min(budget, cfg['adapter']['batch'])
            rng = np.random.default_rng(seed)
            updates = np.array([rng.choice(budget, sz, replace=False) for _ in range(cfg['adapter']['updates'])])
            adapt = (z['adapt'][rows], preprocessed['adapt'][2][rows])
            for mode in ('B4', 'B8', 'BQ'):
                key = f'{mode}_{budget}'
                w, trials, chosen = adapter_fit(cfg, mode, seed, basis, base, adapt, updates, z['select'], parts['select'], ny)
                fixed[key] = w.numpy()
                development[key] = dict(selected_index=chosen, validation_nll=trials[chosen]['validation_nll'], trials=trials,
                                        minibatches_sha256=sha256(updates.tobytes()).hexdigest(),
                                        sampled_issue_sha256=sha256(parts['adapt']['issue'][rows].tobytes()).hexdigest())
        calibrations = {}
        max_jacobian = 0.
        for key, w in fixed.items():
            raw = linear_head(z['calibrate'], torch.from_numpy(w))
            target = parts['calibrate']['target']
            calibrations[key] = calibration(cfg, raw, target, ny)
            max_jacobian = max(max_jacobian, jacobian_error(raw, target, ny))
        if max_jacobian > cfg['tolerances']['jacobian_abs']:
            raise ValueError('Original-scale Student-t NLL Jacobian check failed on calibration')
        np.savez(destination / f'heads_{seed}.npz', **fixed)
        write_json(destination / f'fit_{seed}.json', dict(seed=seed, base_minibatches_sha256=batch_hash,
                   validation=development, calibrations=calibrations, jacobian_max_abs=max_jacobian))
        print(f'Seed {seed} adapter fits and calibration complete', flush=True)


def select_families(cfg, frozen):
    records = [load_json(frozen / f'fit_{seed}.json')['validation'] for seed in cfg['seeds']]
    choices = {}
    for budget in cfg['budgets']:
        scores = {mode: float(np.mean([record[f'{mode}_{budget}']['validation_nll'] for record in records]))
                  for mode in ('B4', 'B8')}
        choices[str(budget)] = dict(family=min(scores, key=scores.get), mean_validation_nll=scores)
    write_json(Path(frozen) / 'comparator_choices.json', choices)
