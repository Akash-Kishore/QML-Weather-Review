"""Check repeat scores and independently reconstruct primary loss and triage results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from offline import CFG, REPLAY, ROOT, hash_file, write


def basic_ap(truth,scores):
    indices=np.argsort(-scores,kind='stable')
    rank=np.flatnonzero(np.r_[scores[indices][1:]!=scores[indices][:-1],True])
    positives=np.cumsum(truth[indices])[rank]
    return float(np.sum(np.diff(np.r_[0,positives])*positives/(rank+1))/positives[-1])


def verify(first,second):
    tol=CFG['tolerance']
    a=json.loads((first/'scores.json').read_text())
    b=json.loads((second/'scores.json').read_text())
    assert a==b
    record=json.loads((first/'run_record.json').read_text())
    assert all(hash_file(ROOT/name)==value for name,value in record['code'].items())
    old=json.loads((first/'chronology.json').read_text())
    new=json.loads((second/'chronology.json').read_text())
    for name,v in old.items():
        for sets,path in [(old,first),(new,second)]:
            if 'frozen_model_sha256' in sets[name]:
                assert sets[name].pop('frozen_model_sha256')==hash_file(path/f'{name}_models.joblib')
        assert v==new[name]
    assert old['before_2024']['calibration_positives']==0
    config=json.loads((REPLAY/('../Fort Dodge HQCNN/settings.json')).resolve().read_text())
    count=loss_count=0
    for policy in ('historical','after_2024'):
        with np.load(first/f'{policy}_predictions.npz') as replay, np.load(second/f'{policy}_predictions.npz') as rep:
            assert replay.files==rep.files
            for name in replay.files:
                np.testing.assert_array_equal(replay[name],rep[name],err_msg=name)
                count+=1
            p={name:replay[name] for name in replay.files}
        y=p['y']
        assert np.array_equal(y,p['target']>=config['threshold_ft'])
        for arm,result in a[policy]['models'].items():
            err=np.where(y,1-p['nominal.'+arm],p['nominal.'+arm])
            scored=result['scores']['all']
            np.testing.assert_allclose([np.dot(err,err)/len(y),-np.log1p(-err).mean()],
                                       [scored['brier'],scored['log_loss']],atol=tol,rtol=0)
            loss_count+=1
        if policy=='historical':
            with np.load(REPLAY/'results'/'traces.npz') as ref:
                np.testing.assert_array_equal(p['issue'],ref['issue'])
                np.testing.assert_allclose(p['nominal.uniform'],ref['nominal.anchor.probability'],atol=tol,rtol=0)
            diff=np.mean([((x:=p[f'nominal.hqcnn_{seed}@1'])-(z:=p[f'nominal.fourier_{seed}@1']))*(x+z-2*y)
                          for seed in CFG['map_seeds']],axis=0)
            primary=a[policy]['contrasts']['hqcnn-fourier@1']
            np.testing.assert_allclose(diff.mean(),primary['mean'],atol=tol,rtol=0)
            start,end=map(lambda d:pd.Timestamp(d,tz='UTC'),CFG['planned_updates']['historical']['evaluate'])
            n=(end-start).days
            dates=(pd.to_datetime(p['issue'],utc=True).normalize()-start).days.to_numpy()
            day=pd.DataFrame({'d':dates,'e':diff}).groupby('d').e.agg(['sum','size']).reindex(np.arange(n),fill_value=0)
            clock=np.arange(n)
            for length in config['resample_days']:
                rng=np.random.default_rng(config['resample_seed'])
                begins=rng.integers(0,n-length+1,(config['resample_draws'],int(np.ceil(n/length))))
                rows=begins[:,clock//length]+clock%length
                means=day['sum'].to_numpy()[rows].sum(axis=1)/day['size'].to_numpy()[rows].sum(axis=1)
                np.testing.assert_allclose(np.quantile(means,[.025,.975]),primary['intervals'][str(length)],atol=tol,rtol=0)
            baseline_err=np.abs(p['nominal.uniform']-y)
            for label in (False,True):
                k=y==label
                ranked=(pd.Series(baseline_err[k]).rank().to_numpy()-.5)/k.sum()
                hard=ranked>=1-CFG['assessment_tail_fraction']
                for model, ap in a[policy]['offline_triage']['average_precision'].items():
                    given=ap[str(int(label))]
                    np.testing.assert_allclose(basic_ap(hard,p[f'triage.{model}'][k]),given,atol=tol,rtol=0)
    result={'equal_summary_values':True,'equal_prediction_and_state_arrays':count,'independent_arm_loss_checks':loss_count,
            'primary_bootstrap_day_lengths':config['resample_days'],'triage_ap_recomputed':True,'nominal_reference_reproduced':True,
            'blocked_refresh_confirmed':True}
    write(first/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=Path)
    parser.add_argument('second',type=Path)
    options=parser.parse_args()
    verify(options.first,options.second)
