"""Compare fixed-budget offline analogue retrieval on the frozen episode splits."""
from collections import defaultdict
from itertools import product
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf

from library import CFG, ROOT, SIGNATURES, write_json


def representative(events, indexes):
    representatives = {}
    for i in sorted(indexes, key=lambda j: (events[j]['anchor_utc'], events[j]['site'])):
        representatives.setdefault(events[i]['storm_group'], i)
    return np.array(list(representatives.values()), dtype=int)


def available(events, candidates, query):
    target = events[query]
    return np.array([i for i in candidates if events[i]['verification_end_utc'] < target['anchor_utc']
                     and events[i]['storm_group'] != target['storm_group']], dtype=int)


def ordered(distances, candidates):
    # Common tie resolution for exact circuit/Fourier paths and all other arms.
    return candidates[np.lexsort((candidates, np.round(distances, 11)))]


def standardize(x, training):
    dev = x[training].reshape(-1, x.shape[-1])
    center = np.nanmedian(dev, axis=0)
    spread = np.maximum(np.nanstd(dev, axis=0), 0.01)
    return (np.where(np.isfinite(x), x, center) - center) / spread


def dtw(a, b):
    cost = cdist(a, b, 'sqeuclidean')
    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0.0
    for i in range(1, len(a) + 1):
        row = np.full(len(b) + 1, np.inf)
        for j in range(max(1, i - 2), min(i + 2, len(b)) + 1):
            row[j] = cost[i - 1, j - 1] + min(previous[j], previous[j - 1], row[j - 1])
        previous = row
    return previous[-1] / a.size


def flat_mse(query, candidates):
    return np.mean((candidates - query).reshape(len(candidates), -1) ** 2, axis=1)


def residual_features(x):
    residuals = x[:, 4:, :2] - 2 * x[:, 2:-2, :2] + x[:, :-4, :2]
    return np.column_stack((np.max(residuals, axis=1), np.min(residuals, axis=1),
                            np.sqrt(np.mean(residuals ** 2, axis=1))))


def classical(x, training, query, candidates, options):
    flat = x.reshape(len(x), -1)
    distances = {}
    if {'raw', 'blend'} & options:
        distances['raw'] = flat_mse(x[query], x[candidates])
    if {'dtw', 'blend'} & options:
        distances['dtw'] = np.array([dtw(x[query], x[i]) for i in candidates])
    if 'blend' in options:
        distances['blend'] = (distances['raw'] + distances['dtw']) / 2
    if 'shrinkage' in options:
        covariance = LedoitWolf().fit(flat[training])
        delta = flat[candidates] - flat[query]
        distances['shrinkage'] = np.einsum('ni,ij,nj->n', delta, covariance.precision_, delta)
    if 'residual_rule' in options:
        summaries = residual_features(x)
        distances['residual_rule'] = flat_mse(summaries[query], summaries[candidates])
    return distances


def tune(x, events, library, tags):
    # The development library is chronological. Earlier retrieved events also fit the fold geometry.
    options = ('raw', 'dtw', 'blend', 'shrinkage')
    precisions = {name: [] for name in options}
    for idx in library:
        earlier = available(events, library, idx)
        if len(earlier) < 6 or not any(tags[idx] & tags[i] for i in earlier):
            continue
        geometry = standardize(x, earlier)
        for name, d in classical(geometry, earlier, idx, earlier, set(options)).items():
            hits = sum(bool(tags[idx] & tags[i]) for i in ordered(d, earlier)[:CFG['review_k']])
            precisions[name].append(hits / CFG['review_k'])
    means = {name: float(np.mean(values)) if values else None for name, values in precisions.items()}
    ranked_means = [means[name] if means[name] is not None else -1 for name in options]
    winner = options[int(np.argmax(ranked_means))]
    return winner, {'selected': winner, 'grid_precision_at_k': means, 'validation_queries': len(precisions[winner])}


def exact_hqcnn(hq, circuit, args, patches, batch):
    # Same 5^4-node Fourier control as the archived exact_control.py.
    order = 5
    nodes = np.array(list(product(2 * np.arange(order) / order, repeat=4)))
    frequencies = np.fft.fftfreq(order) * order
    begin = perf_counter()
    readouts = hq.transformed(nodes, 'hqcnn', args, circuit, batch)
    coefs = np.fft.fftn(readouts.reshape(order, order, order, order, -1), axes=(0, 1, 2, 3)) / len(nodes)
    setup = perf_counter() - begin
    phase = np.exp(1j * np.pi * patches[:, :, None] * frequencies)
    readouts = np.einsum('pa,pb,pc,pd,abcdo->po', phase[:, 0], phase[:, 1], phase[:, 2], phase[:, 3], coefs, optimize=True)
    return readouts.real, setup, float(np.max(np.abs(readouts.imag)))


def mapped_features(x, training):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT.parent / 'Iowa Flood Replay'))
    from replay import load_module
    hq_root = ROOT.parent / 'Fort Dodge HQCNN'
    hq = load_module('event_library_hq', hq_root / 'experiment.py')
    settings = json.loads((hq_root / 'settings.json').read_text(encoding='utf-8'))
    circuit = load_module('event_library_circuit', (hq_root / settings['inputs']['circuit']).resolve())
    timing, geometry, errors = [], {}, {}
    patches = np.tanh(x).reshape(-1, 4)
    batch = settings['inference_batch_patches']
    for seed in CFG['map_seeds']:
        params = hq.mapping_parameters(seed, settings)
        for method in ('fourier', 'no_cnot', 'hqcnn', 'exact_hqcnn'):
            begin = perf_counter()
            setup = 0.0
            if method == 'exact_hqcnn':
                raw, setup, imaginary = exact_hqcnn(hq, circuit, params, patches, batch)
                discrepancy = float(np.max(np.abs(raw - simulated)))
                if max(discrepancy, imaginary) > 1e-12:
                    raise AssertionError('Exact Fourier control disagrees with the fixed circuit')
                errors[str(seed)] = {'max_abs_readout_error': discrepancy, 'max_abs_imaginary_part': imaginary}
            else:
                raw = hq.transformed(patches, method, params, circuit, batch)
                if method == 'hqcnn':
                    simulated = raw
            key = f'{method}_{seed}'
            geometry[key] = standardize(raw.reshape(*x.shape[:2], 8), training)
            timing.append({'method': key, 'setup_s': setup, 'preprocess_s': perf_counter() - begin, 'rank_s': 0.0})
    return geometry, timing, errors


def truth_for(events, tags, query, candidates, signature=None):
    target = tags[query] if signature is None else {signature}
    return {events[i]['event_id'] for i in candidates if tags[i] & target}


def rank_scores(rows, tag=None):
    matched = []
    for row in rows:
        truth = set(row['truth'] if tag is None else row['per_signature_truth'].get(tag, []))
        if truth:
            matched.append((len(truth.intersection(row['top'])), len(truth), row['eligible_count']))
    if not matched:
        return {'queries': 0, 'precision': None, 'recall': None, 'chance_precision': None}
    hits, total, candidates = np.asarray(matched).T
    return {'queries': len(matched), 'precision': float(np.mean(hits / CFG['review_k'])),
            'recall': float(np.mean(hits / total)), 'chance_precision': float(np.mean(total / candidates))}


def contrast(rows, challenger, reference):
    ref = {row['query']: row for row in rows if row['method'] == reference and row['truth']}
    delta = []
    for row in rows:
        if row['method'] == challenger and row['query'] in ref:
            truth = set(row['truth'])
            delta.append((len(truth.intersection(row['top'])) - len(truth.intersection(ref[row['query']]['top']))) / CFG['review_k'])
    if not delta:
        return None
    count = len(delta)
    rng = np.random.default_rng(CFG['bootstrap_seed'])
    draw = rng.integers(0, count, size=(CFG['bootstrap_replicates'], count))
    limits = np.quantile(np.asarray(delta)[draw].mean(axis=1), [0.025, 0.975]).tolist()
    return {'groups': count, 'mean_precision_delta': float(np.mean(delta)), 'percentile_95_interval': limits}


def run(events, x, output, build_seconds):
    tags = [set(event['observed_failure_signatures']) for event in events]
    eligible = [i for i, event in enumerate(events) if not event['exclusions']]
    library = representative(events, [i for i in eligible if events[i]['cohort'] == 'library'])
    test = {site: representative(events, [i for i in eligible if events[i]['site'] == site and
                                         events[i]['cohort'] in ('geographic', 'temporal')])
            for site in ('CIDI4', 'DEWI4', 'CRRI4')}
    begin = perf_counter()
    winner, selection = tune(x, events, library, tags)
    tune_s = perf_counter() - begin
    begin = perf_counter()
    x = standardize(x, library)
    scaling_s = perf_counter() - begin
    mapped, measurements, errors = mapped_features(x, library)
    timing = {rec['method']: rec for rec in measurements}
    for name in ('raw', 'dtw', 'residual_rule', 'tuned_classical'):
        timing[name] = {'method': name, 'setup_s': 0.0, 'preprocess_s': tune_s if name == 'tuned_classical' else 0.0, 'rank_s': 0.0}
    rankings = []
    for site, queries in test.items():
        for i in queries:
            candidates = available(events, library, i)
            if len(candidates) < CFG['review_k']:
                continue
            truth = sorted(truth_for(events, tags, i, candidates))
            per_signature = {tag: sorted(truth_for(events, tags, i, candidates, tag)) for tag in sorted(tags[i])}
            distances = {}
            raw_distance_s = 0.0
            for name in ('raw', 'dtw', 'residual_rule', 'tuned_classical'):
                start = perf_counter()
                kind = winner if name == 'tuned_classical' else name
                distances[name] = classical(x, library, i, candidates, {kind})[kind]
                elapsed = perf_counter() - start
                timing[name]['rank_s'] += elapsed
                if name == 'raw':
                    raw_distance_s = elapsed
            for name, features in mapped.items():
                start = perf_counter()
                distances[name] = (distances['raw'] + flat_mse(features[i], features[candidates])) / 2
                timing[name]['rank_s'] += raw_distance_s + perf_counter() - start
            for name, d in distances.items():
                start = perf_counter()
                order = ordered(d, candidates)
                timing[name]['rank_s'] += perf_counter() - start
                rankings.append({'site': site, 'query': events[i]['event_id'], 'method': name,
                                 'group': events[i]['storm_group'], 'eligible_count': len(candidates),
                                 'truth': truth, 'per_signature_truth': per_signature, 'query_signatures': sorted(tags[i]),
                                 'top': [events[j]['event_id'] for j in order[:CFG['review_k']]]})
    for seed in CFG['map_seeds']:
        simulated = [row['top'] for row in rankings if row['method'] == f'hqcnn_{seed}']
        exact = [row['top'] for row in rankings if row['method'] == f'exact_hqcnn_{seed}']
        errors[str(seed)]['review_lists_equal'] = simulated == exact
        errors[str(seed)]['review_lists_checked'] = len(exact)
    rows_by_site_and_method = defaultdict(list)
    for row in rankings:
        rows_by_site_and_method[(row['site'], row['method'])].append(row)
    all_scores = []
    for (site, method), rows in rows_by_site_and_method.items():
        for signature in ('any_verified_signature', *SIGNATURES):
            tag = None if signature == 'any_verified_signature' else signature
            all_scores.append({'site': site, 'method': method, 'signature': signature, **rank_scores(rows, tag)})
    primary = [row for row in rankings if row['site'] == 'DEWI4']
    for item in timing.values():
        item['common_scaling_s'] = scaling_s
        item['total_s'] = scaling_s + item['preprocess_s'] + item['rank_s']
    write_json(output / 'rankings.json', rankings)
    write_json(output / 'retrieval_summary.json', {
        'library_event_ids': [events[i]['event_id'] for i in library],
        'query_events_by_site': {site: [events[i]['event_id'] for i in queries] for site, queries in test.items()},
        'selection': selection, 'exact_control': errors, 'library_build_s': build_seconds,
        'primary_paired_contrasts_vs_tuned_classical': {method: contrast(primary, method, 'tuned_classical') for method in timing},
    })
    pd.DataFrame(all_scores).to_csv(output / 'retrieval_metrics.csv', index=False)
    pd.DataFrame(timing.values()).to_csv(output / 'offline_timing.csv', index=False)
    return rankings, errors
