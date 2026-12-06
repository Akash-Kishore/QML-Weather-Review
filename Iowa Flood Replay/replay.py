"""Causal historical flood replay and repeated CPU timing for sealed forecast heads."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from platform import processor
import sys
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch


ROOT = Path(__file__).resolve().parent
ARMS = ('stage_logit', 'anchor', 'pool_fourier', 'pool_hqcnn', 'pool_no_cnot')
POOL_MAP = {'pool_fourier': 'fourier', 'pool_hqcnn': 'hqcnn', 'pool_no_cnot': 'no_cnot'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Platform:
    def __init__(self, cfg):
        self.cfg = cfg
        root = (ROOT / cfg['prototype']).resolve()
        self.model_cfg = read(root/'settings.json')
        archive = (root/self.model_cfg['inputs']['archive']).resolve()
        circuit_path = (root/self.model_cfg['inputs']['circuit']).resolve()
        self.hq = load_module('hq_prototype', root/'experiment.py')
        self.circuit = load_module('circuit', circuit_path)
        sys.path.insert(0, str(archive))
        import data
        self.data = data
        self.original = read(archive/'config.json')
        self.original['splits'].update(self.model_cfg['development'])
        seal = read(root/'fitted'/'seal.json')
        file_hashes = self.hq.input_inventory(archive, circuit_path, self.original, self.model_cfg)
        if file_hashes != seal['files'] or any(digest(root/'fitted'/key) != value for key, value in seal['fit'].items()):
            raise ValueError('Prototype seal changed')
        self.seal = digest(root/'fitted'/'seal.json')
        self.test_index = read(archive/'derived'/f'{self.model_cfg["station"]}_audit.json')['splits']['test']['issue_sha256']
        self.state = joblib.load(root/'fitted'/'models.joblib')
        self.grid, self.stage, self.regime, _ = data.build_stage(archive, self.original, self.model_cfg['station'])
        self.hour_grid = self.grid[::60//self.original['windows']['grid_minutes']]
        self.hour_values = self.stage[::60//self.original['windows']['grid_minutes']]
        self.level = cfg['stages_ft']['minor']
        if self.model_cfg['threshold_ft'] != self.level:
            raise ValueError('The replay and fitted model use different event thresholds')

    def part(self, name):
        part, audit = self.data.cases(self.grid, self.stage, self.regime, self.original, name, labels=True)
        if name == 'test' and audit['issue_sha256'] != self.test_index:
            raise ValueError('Test issue hash changed')
        return part

    def stream(self, spec, seed):
        src = self.hour_values.copy()
        rng = np.random.default_rng(seed)
        if 'noise_sd_ft' in spec:
            src += rng.normal(0, spec['noise_sd_ft'], len(src))
        src += spec.get('bias_ft', 0)
        positions = np.arange(len(src))
        if 'outage_hours' in spec:
            starts = rng.random(len(src)) < spec['hourly_start_probability']
            last_start = np.maximum.accumulate(np.where(starts, positions, -len(src)))
            src[positions-last_start < spec['outage_hours']] = np.nan
        last = np.maximum.accumulate(np.where(np.isfinite(src), positions, -1))
        if 'outage_hours' in spec:
            fill = (last >= 0) & (positions-last <= self.cfg['max_archive_fill_hours'])
            src[fill] = src[last[fill]]
        return src, last

    def input(self, part, spec, seed):
        source, last = self.stream(spec, seed)
        ix = pd.to_datetime(part['issue'], utc=True)
        issue = self.hour_grid.get_indexer(ix)
        end = issue-spec.get('lag_hours', 0)
        offsets = np.arange(-self.original['windows']['history_hours'], 1)
        x = end[:, None]+offsets
        if (x < 0).any():
            raise ValueError('Issue is outside the causal source archive')
        histories = source[x]
        age = issue-last[end]
        okay = np.isfinite(histories).all(axis=1) & (age <= self.cfg['max_latest_age_hours'])
        return histories, age, okay

    def features(self, history, calendar):
        return self.hq.stage_features(history, calendar, self.model_cfg['patch_hours'])

    def predict_head(self, key, x):
        return self.hq.calibrated(self.state['models'][key], x, self.state['choices'][key]['calibration'], self.model_cfg)

    def shot_design(self, patches, calendar, map_seed, sample_rng, shots):
        scaled = np.tanh((patches-self.state['center'])/self.state['spread'])
        x = torch.from_numpy(scaled.reshape(-1, 4))
        coeff = self.hq.mapping_parameters(map_seed, self.model_cfg)[0]
        with torch.inference_mode():
            amps = self.circuit.circuit(x, torch.from_numpy(coeff)).numpy()
        draws = [sample_rng.multinomial(shots, prob) @ self.circuit.Z_SIGNS / shots
                 for prob in self.circuit.basis_probabilities(amps)]
        z = np.concatenate(draws, axis=1).reshape(len(calendar), -1)
        if (np.abs(z) > 1).any():
            raise ValueError('Invalid sampled Pauli expectation')
        return np.column_stack((scaled.reshape(len(calendar), -1), calendar, z))

    def probability(self, family, built, calendar, map_rng=None, shots=None):
        patches, trees, simple = built
        if family == 'stage_logit':
            return self.predict_head('stage_logit', simple), None
        tree = self.predict_head('anchor', trees)
        if family == 'anchor':
            return tree, None
        kind = POOL_MAP[family]
        branch = []
        seed_list = self.model_cfg['map_seeds']
        for seed in seed_list:
            if shots:
                if kind != 'hqcnn':
                    raise ValueError('Only the HQCNN has a measured shot diagnostic')
                x = self.shot_design(patches, calendar, seed, map_rng, shots)
            else:
                x = self.hq.patch_design(patches, calendar, self.state, kind, seed, self.model_cfg, self.circuit)
            branch.append(self.predict_head(f'{kind}_{seed}', x))
        w = self.model_cfg['anchor_weight']
        return w*tree+(1-w)*np.mean(branch, axis=0), [w*tree+(1-w)*p for p in branch]

    def batch(self, part, histories, okay):
        calendar = part['calendar'][okay]
        built = self.features(histories[okay], calendar)
        return {key: self.probability(key, built, calendar)[0] for key in ARMS}

    def onsets(self, part, level):
        idx = pd.to_datetime(part['issue'], utc=True)
        start = pd.Timestamp(self.original['splits']['test'][0], tz='UTC')
        end = pd.Timestamp(self.original['splits']['test'][1], tz='UTC')
        n = self.cfg['event_lookback_hours'] * 60 // self.original['windows']['grid_minutes']
        above = self.stage >= level
        changes = np.flatnonzero(above & np.r_[False, np.isfinite(self.stage[:-1]) & ~above[:-1]])
        return [self.grid[i] for i in changes if i >= n and start <= self.grid[i-n] < self.grid[i] < end
                and np.isfinite(self.stage[i-n:i]).all() and not above[i-n:i].any()
                and ((idx >= self.grid[i]-pd.Timedelta(hours=self.cfg['event_lookback_hours'])) & (idx < self.grid[i])).any()]


def evaluate(platform, part, valid, output, cut, history, onsets, nominal=None):
    ix = pd.to_datetime(part['issue'], utc=True)
    y = part['target'] >= platform.level
    current = part['history'][:, -1]
    observed_below = current < platform.level
    full = np.full(len(ix), np.nan)
    full[valid] = output
    exposure = valid & np.isfinite(history[:, -1]) & (history[:, -1] < platform.level)
    flagged = exposure & (full >= cut)
    first = []
    for onset in onsets:
        window = (ix >= onset-pd.Timedelta(hours=platform.cfg['event_lookback_hours'])) & (ix < onset)
        found = ix[flagged & window]
        first.append({'utc': onset.isoformat(), 'lead_hours': (onset-found[0]).total_seconds()/3600 if len(found) else None,
                      'eligible': int((window & observed_below).sum()), 'available': int((window & observed_below & valid).sum())})
    scores = platform.hq.metric(y[valid], full[valid])
    scores['auroc'] = float(roc_auc_score(y[valid], full[valid])) if np.unique(y[valid]).size == 2 else None
    result = {'issues': len(y), 'available': int(valid.sum()), 'positives': int(y.sum()), 'scored_positives': int(y[valid].sum()),
              'observed_below': int(observed_below.sum()), 'below_unavailable': int((observed_below & ~valid).sum()),
              'nominally_below_true_flags': int((y & observed_below & flagged).sum()),
              'nominally_below_false_flags': int((~y & observed_below & flagged).sum()),
              'flags_already_above_in_truth': int((~observed_below & flagged).sum()), 'onsets': first, **scores}
    if nominal is not None:
        result['brier_delta_vs_same_nominal'] = float(scores['brier']-np.mean((nominal[valid]-y[valid])**2))
    return result, full, flagged


def intercept(p, y, config):
    log_odds = logit(p)
    def loss(offset):
        total = log_odds+offset
        return np.mean(np.logaddexp(0, total) - y*total)
    fit = minimize_scalar(loss, bounds=config['adapt_intercept_bounds'], method='bounded')
    if not fit.success:
        raise ValueError('Development intercept did not converge')
    return float(fit.x)


def subset(part, mask):
    return {key: value[mask] for key, value in part.items()}


def summarize_time(ms):
    return {'median': float(np.median(ms)), 'p95': float(np.quantile(ms, 0.95)),
            'min': float(np.min(ms)), 'max': float(np.max(ms)), 'n': len(ms)}


def timings(platform, event, cutoff):
    cfg = platform.cfg
    selected = np.linspace(0, len(event['issue'])-1, cfg['timing_issues'], dtype=int)
    rows = []
    for run in range(cfg['timing_repeats']):
        order = ARMS[run:]+ARMS[:run]
        for j in np.r_[selected[:cfg['timing_warmups']], selected]:
            for arm in order:
                start = perf_counter_ns()
                history, calendar = event['history'][j:j+1], event['calendar'][j:j+1]
                built = platform.features(history, calendar)
                p, __ = platform.probability(arm, built, calendar)
                flagged = bool(history[0,-1] < platform.level and p[0] >= cutoff[arm])
                elapsed = (perf_counter_ns()-start)/1e6
                rows.append((run, int(j), arm, float(p[0]), flagged, elapsed))
        del rows[-(len(selected)+cfg['timing_warmups'])*len(order):-(len(selected)*len(order))]
    frame = pd.DataFrame(rows, columns=['run','event_row','model','probability','flagged','ms'])
    return frame, {key: summarize_time(frame.loc[frame.model == key,'ms']) for key in ARMS}


def fit_timings(platform):
    train, dev = [platform.part(name) for name in ('train','calibrate')]
    feats = [platform.features(part['history'], part['calendar']) for part in (train,dev)]
    labels = [(part['target'] >= platform.level).astype(int) for part in (train,dev)]
    rows = []
    families = ('anchor', 'fourier', 'hqcnn', 'no_cnot', 'stage_logit')
    for run in range(platform.cfg['timing_repeats']):
        for kind in families[run:]+families[:run]:
            generation, train_time, cal_time = [], [], []
            for seed in platform.model_cfg['map_seeds'] if kind in POOL_MAP.values() else [None]:
                start = perf_counter_ns()
                if seed is None:
                    x = [values[1 if kind == 'anchor' else 2] for values in feats]
                    key = kind
                else:
                    x = [platform.hq.patch_design(built[0], part['calendar'], platform.state, kind, seed,
                                                  platform.model_cfg, platform.circuit) for built,part in zip(feats,(train,dev))]
                    key = f'{kind}_{seed}'
                middle = perf_counter_ns()
                model = clone(platform.state['models'][key]).fit(x[0], labels[0])
                trained = perf_counter_ns()
                cal = platform.hq.calibrate(platform.hq.probability(model,x[1]), labels[1], platform.model_cfg)
                end = perf_counter_ns()
                np.testing.assert_allclose(cal, platform.state['choices'][key]['calibration'],
                                           atol=platform.cfg['float_absolute_tolerance'], rtol=0)
                np.testing.assert_allclose(platform.hq.probability(model,x[1]),platform.hq.probability(platform.state['models'][key],x[1]),
                                           atol=platform.cfg['float_absolute_tolerance'], rtol=0)
                generation.append((middle-start)/1e9)
                train_time.append((trained-middle)/1e9)
                cal_time.append((end-trained)/1e9)
            rows.append((run,kind,np.sum(generation),np.sum(train_time),np.sum(cal_time),sum(generation+train_time+cal_time)))
    return pd.DataFrame(rows, columns=['run','branch','design_s','fit_s','calibration_s','total_s'])


def run(cfg, target, profile):
    started = perf_counter_ns()
    platform = Platform(cfg)
    setup_s = (perf_counter_ns()-started)/1e9
    target.mkdir(parents=True, exist_ok=False)
    write(target/'run_record.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'prototype_seal': platform.seal,
                                     'code': {key:digest(ROOT/key) for key in ('replay.py','settings.json','protocol.md')},
                                     'python': platform.hq.environment(), 'cpu': processor(),
                                     'threads': cfg['threads']})
    calibration = platform.part('calibrate')
    levels = cfg['stages_ft']
    below = calibration['history'][:, -1] < platform.level
    nominal_cal = platform.batch(calibration, calibration['history'], np.ones(len(below),dtype=bool))
    cutoffs = {str(frac): {key: platform.hq.chosen_threshold(p[below],frac) for key,p in nominal_cal.items()}
               for frac in cfg['review_budget']}
    primary = cutoffs[str(cfg['primary_review_budget'])]
    test = platform.part('test')
    issue = pd.to_datetime(test['issue'],utc=True)
    lo, hi = [pd.Timestamp(cfg['event'][key],tz='UTC') for key in ('start_utc','end_utc_exclusive')]
    event_mask = (issue >= lo)&(issue < hi)
    event = subset(test,event_mask)
    onsets = platform.onsets(test,platform.level)
    event_onsets = [i for i in onsets if lo <= i < hi]
    nominal = platform.batch(test,test['history'],np.ones(len(issue),dtype=bool))
    perturbations, arrays, budgets = {}, {}, {}
    scenario_timer = {}
    for scenario,spec in cfg['scenarios'].items():
        seeds = cfg['scenario_seeds'] if 'noise_sd_ft' in spec or 'outage_hours' in spec else [None]
        for seed in seeds:
            run_id = scenario if seed is None else f'{scenario}_{seed}'
            scenario_start = perf_counter_ns()
            h, age, v = platform.input(test,spec,seed)
            p = platform.batch(test,h,v)
            if not spec:
                if not v.all() or not np.array_equal(h,test['history']):
                    raise ValueError('Nominal replay diverges from the pinned causal window')
                for key in ARMS:
                    np.testing.assert_array_equal(p[key],nominal[key])
            adapted = {}
            if spec:
                ch, _, cv = platform.input(calibration,spec,seed)
                cp = platform.batch(calibration,ch,cv)
                for key,prob in cp.items():
                    f = intercept(prob,calibration['target'][cv]>=platform.level,cfg)
                    corrected = np.clip(expit(logit(p[key])+f), platform.model_cfg['probability_floor'],
                                        1-platform.model_cfg['probability_floor'])
                    adapted[key] = (f,corrected)
            bundle = {'scenario':scenario,'seed':seed,'arms':{},'event':{}}
            for key,value in p.items():
                score, full, flagged = evaluate(platform,test,v,value,primary[key],h,onsets,nominal[key])
                arrays[f'{run_id}.{key}.probability'] = full
                arrays[f'{run_id}.{key}.flag'] = flagged
                bundle['arms'][key] = score
                event_score,_,_ = evaluate(platform,event,v[event_mask],full[event_mask][v[event_mask]],primary[key],
                                           h[event_mask],event_onsets,nominal[key][event_mask])
                bundle['event'][key] = event_score
                if key in adapted:
                    correction, corrected = adapted[key]
                    adj, adj_full, adj_flag = evaluate(platform,test,v,corrected,primary[key],h,onsets,nominal[key])
                    score['adaptation'] = {'intercept':correction,'brier':adj['brier'],
                                           'log_loss':adj['log_loss'],'onsets':adj['onsets'],
                                           'false_flags':adj['nominally_below_false_flags'],
                                           'true_flags':adj['nominally_below_true_flags']}
                    arrays[f'{run_id}.{key}.adapt_probability'] = adj_full
                    arrays[f'{run_id}.{key}.adapt_flag'] = adj_flag
            arrays[f'{run_id}.availability'] = v
            arrays[f'{run_id}.age'] = age
            arrays[f'{run_id}.latest'] = h[:, -1]
            perturbations[run_id] = bundle
            scenario_timer[run_id] = (perf_counter_ns()-scenario_start)/1e9
    for frac,cut in cutoffs.items():
        budgets[frac] = {key:evaluate(platform,test,np.ones(len(issue),dtype=bool),p,cut[key],test['history'],onsets)[0]
                         for key,p in nominal.items()}
    shot_results = {}
    built = platform.features(event['history'],event['calendar'])
    exact, _ = platform.probability('pool_hqcnn',built,event['calendar'])
    shot_ok = np.ones(len(exact),dtype=bool)
    for size in cfg['shots_per_basis']:
        for seed in cfg['scenario_seeds']:
            rng = np.random.default_rng(seed)
            start = perf_counter_ns()
            p,_ = platform.probability('pool_hqcnn',built,event['calendar'],rng,size)
            elapsed = (perf_counter_ns()-start)/1e9
            score,_,_ = evaluate(platform,event,shot_ok,p,primary['pool_hqcnn'],event['history'],event_onsets,exact)
            key = f'{size}_{seed}'
            score.update(shots=size, seed=seed, mean_abs_probability_shift=float(np.mean(np.abs(p-exact))))
            shot_results[key] = score
            arrays[f'shots.{key}.probability'] = p
            arrays[f'shots.{key}.wall_seconds'] = np.array(elapsed)
    event_maps = {}
    for family in ('pool_fourier','pool_hqcnn','pool_no_cnot'):
        _, pieces = platform.probability(family,built,event['calendar'])
        event_maps[family] = {str(seed): evaluate(platform,event,shot_ok,p,primary[family],event['history'],event_onsets)[0]
                              for seed,p in zip(platform.model_cfg['map_seeds'],pieces)}
    frame, time_result = timings(platform,event,primary) if profile else (None,None)
    if profile:
        frame.to_csv(target/'latency.csv',index=False)
        fits = fit_timings(platform)
        fits.to_csv(target/'fit_time.csv',index=False)
        write(target/'timing_summary.json', {'warmed_ms':time_result, 'refit_s':{key:summarize_time(group.total_s)
                                                                               for key,group in fits.groupby('branch')},
                                            'archive_model_setup_s':setup_s,'scenario_batch_s':scenario_timer,
                                            'run_before_output_s':(perf_counter_ns()-started)/1e9})
    if len(event_onsets) != 1:
        raise ValueError('Verify the intended historical episode before summarizing it')
    select_native = (platform.grid >= lo)&(platform.grid < hi)
    stage_event = platform.stage[select_native]
    native_ix = platform.grid[select_native]
    max_pos = np.nanargmax(stage_event)
    native_hour = pd.DatetimeIndex(native_ix)
    observed_levels = {key: {'first_crossing_utc':next((value.isoformat() for value in native_hour[stage_event >= value_ft]),None),
                              'hours_on_native_grid':float((stage_event >= value_ft).sum()*platform.original['windows']['grid_minutes']/60)}
                       for key,value_ft in levels.items()}
    write(target/'replay_summary.json', {'event':{'start_utc':lo.isoformat(),'end_utc':hi.isoformat(),'issues':len(event['issue']),
                                                 'crest_ft':float(stage_event[max_pos]),'crest_utc':native_ix[max_pos].isoformat(),
                                                 'stage_levels':observed_levels,'onsets':[i.isoformat() for i in event_onsets]},
                                         'cutoffs':cutoffs,'scenarios':perturbations,'budget_sensitivity':budgets,
                                         'shot_sensitivity':shot_results,'map_seed_event':event_maps})
    np.savez_compressed(target/'traces.npz',issue=test['issue'],current=test['history'][:,-1],target=test['target'],
                        event_mask=event_mask,stage_event=stage_event,stage_event_utc=native_ix.asi8,**arrays)
    print(json.dumps({'event_issues':len(event['issue']),'test_issues':len(issue),'runs':len(perturbations),
                      'shot_runs':len(shot_results),'results':str(target)},indent=2))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output', required=True, type=Path)
    args.add_argument('--skip-timing',action='store_true')
    options = args.parse_args()
    settings = read(ROOT/'settings.json')
    torch.set_num_threads(settings['threads'])
    with threadpool_limits(limits=settings['threads']):
        run(settings,options.output,not options.skip_timing)
