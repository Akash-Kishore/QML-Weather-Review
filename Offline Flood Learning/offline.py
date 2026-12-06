"""Train classical trees with offline circuit-assisted failure weighting."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'settings.json').read_text())
REPLAY = (ROOT/CFG['prior_replay']).resolve()
sys.path.insert(0,str(REPLAY))
from replay import Platform, evaluate, subset

MAPS = ('fourier','hqcnn','no_cnot')
SINGLE = ('uniform','raw','direct')
HOUR_NS = int(pd.Timedelta(hours=1).value)
DAY_NS = 24*HOUR_NS


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def utc(value):
    return pd.Timestamp(value,tz='UTC')


def part(platform,name,span):
    cfg = platform.original | {'splits':platform.original['splits'] | {name:span}}
    return platform.data.cases(platform.grid,platform.stage,platform.regime,cfg,name,labels=True)[0]


def ranking(x):
    return (rankdata(x,method='average')-.5)/len(x)


def classes(x,y):
    out = np.empty(len(y))
    for label in (False,True):
        ix = y==label
        out[ix] = ranking(x[ix])
    return out


def chronological_errors(platform, train, features, y):
    issues = pd.to_datetime(train['issue'],utc=True)
    error = np.full(len(y),np.nan)
    folds = []
    for year in sorted(set(issues.year)):
        if year < CFG['first_residual_year']:
            continue
        split = utc(f'{year}-01-01')
        next_split = utc(f'{year+1}-01-01')
        earlier = issues+pd.Timedelta(hours=platform.original['windows']['horizon_hours']) < split
        assess = (issues>=split) & (issues+pd.Timedelta(hours=platform.original['windows']['horizon_hours']) < next_split)
        model = clone(platform.state['models']['anchor']).fit(features[earlier],y[earlier])
        error[assess] = np.abs(model.predict_proba(features[assess])[:,1]-y[assess])
        folds.append({'year':int(year),'earlier_rows':int(earlier.sum()),'assessed':int(assess.sum()),
                      'latest_training_target_utc':(issues[earlier][-1]+pd.Timedelta(hours=24)).isoformat()})
    return error,folds


def select_prototypes(issues,error,y):
    picked = {}
    separation = CFG['prototype_separation_days']*DAY_NS
    for label in (False,True):
        candidates = np.flatnonzero((y==label)&np.isfinite(error))
        order = candidates[np.argsort(-error[candidates],kind='stable')]
        keep = []
        for row in order:
            if all(abs(issues[row]-issues[other])>=separation for other in keep):
                keep.append(int(row))
            if len(keep)==CFG['prototype_limit_per_class']:
                break
        if len(keep)<2:
            raise ValueError('Insufficient independent-time training prototypes for a class')
        picked[label] = np.array(keep)
    return picked


def scaled_patch(platform,patches):
    quartiles = np.quantile(patches.reshape(-1,4),[.25,.5,.75],axis=0)
    return {'center':quartiles[1],'spread':np.maximum(quartiles[2]-quartiles[0],platform.model_cfg['scale_floor_ft'])}


def inputs(platform,patches,cal,scale,kind,seed=None):
    if kind=='raw':
        values = np.tanh((patches-scale['center'])/scale['spread'])
        return np.column_stack((values.reshape(len(cal),-1),cal))
    design = platform.hq.patch_design(patches,cal,scale,kind,seed,platform.model_cfg,platform.circuit)
    return design[:,patches.shape[1]*patches.shape[2]+cal.shape[1]:]


def distances(x,z):
    out = np.einsum('ij,ij->i',x,x)[:,None]+np.einsum('ij,ij->i',z,z)-2*(x@z.T)
    return np.maximum(0,out)/x.shape[1]


def signatures(x,anchors,normalization=None):
    if normalization is None:
        avg,sd = x.mean(axis=0),x.std(axis=0)
        # A near-constant observable should not dominate similarity.
        normalization = avg,np.maximum(sd,.05)
    avg,sd = normalization
    return distances((x-avg)/sd,(anchors-avg)/sd),normalization


def proximity(distance, issues, prototype_issue, prototype_y, query_y):
    wrong_group = query_y[:,None] != prototype_y
    near_same_time = np.abs(issues[:,None]-prototype_issue)<CFG['prototype_separation_days']*DAY_NS
    allowed = np.where(wrong_group|near_same_time,np.inf,distance)
    closest = allowed.min(axis=1)
    if not np.isfinite(closest).all():
        raise ValueError('Missing time-separated prototype for existing target class')
    return -closest


def make_weights(rank,y,boost):
    weights = 1+boost*rank
    for label in (False,True):
        ix = y==label
        weights[ix] /= weights[ix].mean()
    return weights


def fit_update(platform, train, cal, name, out, timing):
    t0 = perf_counter()
    patches,x,_ = platform.features(train['history'],train['calendar'])
    _,xc,_ = platform.features(cal['history'],cal['calendar'])
    y,yc = train['target']>=platform.level,cal['target']>=platform.level
    if np.unique(yc).size<2:
        return {'blocked':'calibration lacks both classes','calibration_rows':len(yc),'calibration_positives':int(yc.sum())}
    y_out,folds = chronological_errors(platform,train,x,y)
    timing[f'{name}.out_of_fold_s'] = perf_counter()-t0
    selected = select_prototypes(train['issue'],y_out,y)
    proto = np.concatenate(list(selected.values()))
    pi,py = train['issue'][proto],y[proto]
    scale = scaled_patch(platform,patches)
    raw_x = inputs(platform,patches,train['calendar'],scale,'raw')
    raw_d, raw_norm = signatures(raw_x,raw_x[proto])
    direct = np.full(len(y),.5)
    for label in (False,True):
        mask = (y==label)&np.isfinite(y_out)
        direct[mask] = ranking(y_out[mask])
    task_rank = {'uniform':None, 'direct':direct, 'raw':classes(proximity(raw_d,train['issue'],pi,py,y),y)}
    geometry = {'raw':(raw_x[proto],raw_norm)}
    for method in MAPS:
        for seed in CFG['map_seeds']:
            key = f'{method}_{seed}'
            ts = perf_counter()
            v = inputs(platform,patches,train['calendar'],scale,method,seed)
            d,normalization = signatures(v,v[proto])
            task_rank[key] = classes(proximity(.5*(raw_d+d),train['issue'],pi,py,y),y)
            geometry[key] = (v[proto],normalization)
            timing[f'{name}.{key}.offline_embedding_s'] = perf_counter()-ts
    modelset = {}
    for boost in CFG['boosts']:
        for key,rank in task_rank.items():
            if key=='uniform' and boost!=CFG['boosts'][0]:
                continue
            tag = key if key=='uniform' else f'{key}@{boost:g}'
            start = perf_counter()
            weights = None if rank is None else make_weights(rank,y,boost)
            model = clone(platform.state['models']['anchor']).fit(x,y,sample_weight=weights)
            calibration = platform.hq.calibrate(model.predict_proba(xc)[:,1],yc.astype(int),platform.model_cfg)
            cp = platform.hq.calibrated(model,xc,calibration,platform.model_cfg)
            devbelow = cal['history'][:,-1]<platform.level
            cutoff = platform.hq.chosen_threshold(cp[devbelow],platform.model_cfg['alert_budget'])
            modelset[tag] = (model,calibration,cutoff)
            timing[f'{name}.{tag}.fit_and_calibrate_s'] = perf_counter()-start
    result = {'models':modelset,'geometry':geometry,'scale':scale,'prototype_issue':pi,'prototype_y':py}
    joblib.dump(result,out/f'{name}_models.joblib',compress=3)
    meta = {'folds':folds,'train_rows':len(y),'train_positives':int(y.sum()),'calibration_rows':len(yc),
            'calibration_positives':int(yc.sum()), 'prototype_rows':[{'utc':pd.Timestamp(train['issue'][i],tz='UTC').isoformat(),
             'observed_exceedance':bool(y[i]),'out_of_fold_absolute_error':float(y_out[i])} for i in proto],
            'calibration_parameters':{key:{'slope':value[1][0],'intercept':value[1][1],'cutoff':value[2]}
                                      for key,value in modelset.items()}}
    return meta


def predict(platform, state, x):
    return {key:platform.hq.calibrated(model,x,c,platform.model_cfg) for key,(model,c,_) in state['models'].items()}


def cohorts(platform,test,span):
    issues = pd.to_datetime(test['issue'],utc=True)
    begin,end = (utc(platform.cfg['event'][key]) for key in ('start_utc','end_utc_exclusive'))
    before = test['history'][:,-1]<platform.level
    begin_test,end_test = map(utc,span)
    return {'all':np.ones(len(issues),dtype=bool),'below_stage':before,'june_event':(issues>=begin)&(issues<end),
            '2025':(issues>=utc('2025-01-01'))&(issues>=begin_test)&(issues<end_test)}


def pattern_check(platform,test,state,p):
    patches,_,_ = platform.features(test['history'],test['calendar'])
    cal = test['calendar']
    y = test['target']>=platform.level
    raw = inputs(platform,patches,cal,state['scale'],'raw')
    raw_d,_ = signatures(raw,*state['geometry']['raw'])
    distance = {'raw':raw_d}
    for method in MAPS:
        for seed in CFG['map_seeds']:
            key = f'{method}_{seed}'
            v = inputs(platform,patches,cal,state['scale'],method,seed)
            d,_ = signatures(v,*state['geometry'][key])
            distance[key] = .5*(raw_d+d)
    hardness = np.abs(p-y)
    ranks = classes(hardness,y)
    # Hardness ranks are evaluation labels derived after outcomes mature.
    hard = ranks >= 1-CFG['assessment_tail_fraction']
    stats, arrays = {}, {}
    for key,d in distance.items():
        a = proximity(d,test['issue'],state['prototype_issue'],state['prototype_y'],y)
        arrays[key] = a
        stats[key] = {str(int(label)):float(average_precision_score(hard[y==label],a[y==label])) for label in (False,True)}
    top = np.flatnonzero(y)[np.argsort(-hardness[y],kind='stable')[:8]]
    preview = [{'utc':pd.Timestamp(test['issue'][i],tz='UTC').isoformat(),'baseline_error':float(hardness[i]),
                'analog_percentiles':{key:float((a[y]<=a[i]).mean()) for key,a in arrays.items()}} for i in top]
    return {'average_precision':stats,'hard_positive_issues':int((hard&y).sum()),'hard_negative_issues':int((hard&~y).sum()),
            'examples':preview}, arrays


def contrast(platform,y, candidates, b, dates, ndays):
    numerator = np.mean([(p-y)**2-(q-y)**2 for p,q in zip(candidates,b,strict=True)],axis=0)
    # Build the same paired loss sequence without replacing the actual single-model forecasts.
    count = np.bincount(dates,minlength=ndays)
    daily = np.bincount(dates,weights=numerator,minlength=ndays)
    cs,ct = np.r_[0,np.cumsum(daily)],np.r_[0,np.cumsum(count)]
    intervals = {}
    for length in platform.model_cfg['resample_days']:
        rng = np.random.default_rng(platform.model_cfg['resample_seed'])
        size = np.minimum(length,ndays-np.arange(0,ndays,length))
        starts = rng.integers(0,ndays-length+1,(platform.model_cfg['resample_draws'],len(size)))
        ends = starts+size
        means = (cs[ends]-cs[starts]).sum(axis=1)/(ct[ends]-ct[starts]).sum(axis=1)
        intervals[str(length)] = np.quantile(means,[.025,.975]).tolist()
    return {'mean':float(numerator.mean()),'intervals':intervals}


def score_update(platform,state,test,span, inc=None, analyze_patterns=True):
    _,x,_ = platform.features(test['history'],test['calendar'])
    p = predict(platform,state,x)
    y = test['target']>=platform.level
    cases = cohorts(platform,test,span)
    onsets = platform.onsets(test,platform.level)
    ix = pd.to_datetime(test['issue'],utc=True)
    begin,end = map(utc,span)
    onsets = [o for o in onsets if begin<=o<end]
    lag_h,_,okay = platform.input(test,{'lag_hours':CFG['archive_lag_hours']},None)
    _,lag_x,_ = platform.features(lag_h[okay],test['calendar'][okay])
    px = predict(platform,state,lag_x)
    cases['lag_common_nominal'] = okay
    metrics = {}
    for key,model_p in p.items():
        _,_,cut = state['models'][key]
        decision,*_ = evaluate(platform,test,cases['all'],model_p,cut,test['history'],onsets)
        group = {label:platform.hq.metric(y[m],model_p[m]) | {'issues':int(m.sum()),'positives':int(y[m].sum())}
                 for label,m in cases.items() if m.any()}
        group['lag_common_delayed'] = platform.hq.metric(y[okay],px[key]) | {'issues':int(okay.sum())}
        metrics[key] = {'scores':group,'policy':decision}
    time_day = (ix.normalize()-begin).days.to_numpy()
    ndays = (end-begin).days
    def members(family,boost):
        if family=='uniform':
            return [p[family]]
        if family in SINGLE:
            return [p[f'{family}@{boost:g}']]
        return [p[f'{family}_{seed}@{boost:g}'] for seed in CFG['map_seeds']]
    paired = {}
    links = [('hqcnn','fourier'),('hqcnn','no_cnot'),('hqcnn','raw'),('hqcnn','uniform'),('direct','uniform')]
    for boost in CFG['boosts']:
        for left,right in links:
            a,b = members(left,boost),members(right,boost)
            if len(b)==1:
                b *= len(a)
            # The longer original test cohort is the only inferential comparison.
            paired[f'{left}-{right}@{boost:g}'] = (contrast(platform,y,a,b,time_day,ndays) if analyze_patterns
                else {'mean':float(np.mean([(v-y)**2-(w-y)**2 for v,w in zip(a,b,strict=True)]))})
    result = {'issues':len(y),'positives':int(y.sum()),'models':metrics,'contrasts':paired}
    data = {'issue':test['issue'],'y':y,'target':test['target'],'lag_available':okay,
            **{f'nominal.{key}':value for key,value in p.items()},**{f'delayed.{key}':value for key,value in px.items()}}
    if analyze_patterns:
        pat, values = pattern_check(platform,test,state,p['uniform'])
        result['offline_triage'] = pat
        data.update({f'triage.{key}':value for key,value in values.items()})
    if inc:
        incumbent_model = joblib.load(inc)
        inc_p = predict(platform,incumbent_model,x)
        result['incumbent_same_issues'] = {key:platform.hq.metric(y,value) for key,value in inc_p.items()}
    return result, data


def latency(platform, state, test):
    arms = ('uniform','fourier_11@1','hqcnn_11@1')
    positions = np.linspace(0,len(test['issue'])-1,CFG['timing_issues'],dtype=int)
    measured = {key:[] for key in arms}
    for repetition in range(CFG['timing_repeats']):
        order = arms[repetition:]+arms[:repetition]
        for step,j in enumerate(np.r_[positions[:3],positions]):
            for key in order:
                model,cal,_ = state['models'][key]
                start = perf_counter()
                _,x,_ = platform.features(test['history'][j:j+1],test['calendar'][j:j+1])
                platform.hq.calibrated(model,x,cal,platform.model_cfg)
                elapsed = (perf_counter()-start)*1000
                if step>=3:
                    measured[key].append(elapsed)
    return {key:{'median_ms':float(np.median(samples)),'p95_ms':float(np.quantile(samples,.95)),
                 'samples':len(samples)} for key,samples in measured.items()}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    started = perf_counter()
    replay_cfg = json.loads((REPLAY/'settings.json').read_text())
    platform = Platform(replay_cfg)
    record = {'started_utc':datetime.now(timezone.utc).isoformat(),'prototype_seal':platform.seal,
              'code':{name:hash_file(ROOT/name) for name in ('offline.py','settings.json','protocol.md')},
              'environment':platform.hq.environment(),'threads':CFG['threads']}
    write(out/'run_record.json',record)
    stats, timing, chronology = {}, {}, {}
    for name, dates in CFG['planned_updates'].items():
        train = part(platform,'offline_train',dates['train'])
        cal = part(platform,'offline_calibrate',dates['calibrate'])
        meta = fit_update(platform,train,cal,name,out,timing)
        chronology[name] = meta
        if 'blocked' in meta:
            continue
        model_file = out/f'{name}_models.joblib'
        meta['frozen_model_sha256'] = hash_file(model_file)
        write(out/'chronology.json',chronology)
        if any(hash_file(ROOT/f)!=value for f,value in record['code'].items()):
            raise ValueError('Code changed after configuration freeze')
        where = 'test' if name=='historical' else 'offline_evaluate'
        test = platform.part(where) if where=='test' else part(platform,where,dates['evaluate'])
        trained = joblib.load(model_file)
        reference_file = out/'historical_models.joblib' if name=='after_2024' else None
        stats[name], arrays = score_update(platform,trained,test,dates['evaluate'],reference_file,name=='historical')
        np.savez_compressed(out/f'{name}_predictions.npz',**arrays)
        if name=='historical':
            timing['live_classical_only'] = latency(platform,trained,test)
        print(name,stats[name]['issues'],stats[name]['positives'],stats[name]['contrasts']['hqcnn-fourier@1'],flush=True)
    timing['total_wall_s'] = perf_counter()-started
    write(out/'scores.json',stats)
    write(out/'chronology.json',chronology)
    write(out/'timing.json',timing)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg = parser.parse_args()
    torch.set_num_threads(CFG['threads'])
    with threadpool_limits(limits=CFG['threads']):
        run(arg.output)
