"""Check score replay, event leads and reproducibility independently of the reporter."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import ARMS, ROOT, digest, read, write


def check(original, repeat):
    cfg = read(ROOT/'settings.json')
    outcome = read(original/'replay_summary.json')
    record = read(original/'run_record.json')
    assert all(digest(ROOT/key) == expected for key,expected in record['code'].items())
    assert (original/'replay_summary.json').read_bytes() == (repeat/'replay_summary.json').read_bytes()
    comparison_count = 0
    scored = 0
    adaptation = 0
    scenario_count = 0
    with np.load(original/'traces.npz') as first, np.load(repeat/'traces.npz') as second:
        assert first.files == second.files
        for key in first.files:
            if not key.endswith('wall_seconds'):
                np.testing.assert_array_equal(first[key],second[key],err_msg=key)
                comparison_count += 1
        level = cfg['stages_ft']['minor']
        truth = first['target'] >= level
        x = first['current']
        below = x < level
        event = first['event_mask']
        tick = pd.to_datetime(first['issue'],utc=True)
        tol = cfg['float_absolute_tolerance']
        for scenario,run in outcome['scenarios'].items():
            valid = first[f'{scenario}.availability']
            age = first[f'{scenario}.age']
            latest = first[f'{scenario}.latest']
            assert np.all(age[valid] <= cfg['max_latest_age_hours'])
            if scenario.startswith('delay_'):
                delay = cfg['scenarios'][scenario]['lag_hours']
                positions = tick.get_indexer(tick-pd.Timedelta(hours=delay))
                known = valid & (positions >= 0)
                np.testing.assert_array_equal(latest[known],x[positions[known]])
                assert np.all(age[known] == delay)
            scenario_count += 1
            for arm in ARMS:
                score = run['arms'][arm]
                e_score = run['event'][arm]
                p = first[f'{scenario}.{arm}.probability']
                flag = first[f'{scenario}.{arm}.flag']
                np.testing.assert_array_equal(np.isfinite(p),valid)
                err = np.where(truth,1-p,p)
                observed_brier = np.dot(err[valid],err[valid])/valid.sum()
                np.testing.assert_allclose(observed_brier,score['brier'],atol=tol,rtol=0)
                np.testing.assert_allclose(-np.log1p(-err[valid]).mean(),score['log_loss'],atol=tol,rtol=0)
                np.testing.assert_allclose(np.mean(err[valid & event]**2),e_score['brier'],atol=tol,rtol=0)
                cut = outcome['cutoffs'][str(cfg['primary_review_budget'])][arm]
                np.testing.assert_array_equal(valid & (latest < level) & (p >= cut),flag)
                assert int(np.sum(flag & below & ~truth)) == score['nominally_below_false_flags']
                assert int(np.sum(flag & below & truth)) == score['nominally_below_true_flags']
                for onset in score['onsets']:
                    time = pd.Timestamp(onset['utc'])
                    lag = (time-tick).total_seconds()/3600
                    hit = (lag > 0) & (lag <= cfg['event_lookback_hours']) & flag
                    assert (float(lag[hit].max()) if hit.any() else None) == onset['lead_hours']
                if 'adaptation' in score:
                    corrected = first[f'{scenario}.{arm}.adapt_probability'][valid]
                    np.testing.assert_allclose(np.mean((corrected-truth[valid])**2),score['adaptation']['brier'],atol=tol,rtol=0)
                    adaptation += 1
                scored += 1
        native_stage = first['stage_event']
        native_time = pd.to_datetime(first['stage_event_utc'],utc=True)
        # Read the local crest and each observed category directly from native samples.
        assert np.nanmax(native_stage) == outcome['event']['crest_ft']
        assert native_time[np.nanargmax(native_stage)].isoformat() == outcome['event']['crest_utc']
        for name,height in cfg['stages_ft'].items():
            actual = np.flatnonzero(native_stage >= height)
            assert outcome['event']['stage_levels'][name]['first_crossing_utc'] == native_time[actual[0]].isoformat()
        prior = (ROOT/cfg['prototype']).resolve()/'results'/'scores.json'
        original_arms = read(prior)['cohorts']['hourly']['scores']
        for arm in ARMS:
            assert nominally_equal(original_arms[arm]['brier'],outcome['scenarios']['nominal']['arms'][arm]['brier'],tol)
    latency = pd.read_csv(original/'latency.csv')
    assert (latency.groupby('model').size() == cfg['timing_issues']*cfg['timing_repeats']).all()
    fits = pd.read_csv(original/'fit_time.csv')
    assert (fits.groupby('branch').size() == cfg['timing_repeats']).all()
    np.testing.assert_allclose(fits[['design_s','fit_s','calibration_s']].sum(axis=1),fits.total_s,atol=tol,rtol=0)
    return {'score_json_byte_identical':True, 'bitwise_equal_prediction_and_state_arrays':comparison_count,
            'scenario_model_scores_checked':scored, 'adapted_model_scores_checked':adaptation,
            'scenario_count':scenario_count,'shot_runs_equal':len(outcome['shot_sensitivity']),
            'nominal_prototype_brier_equal':True,'observed_crest_and_crossings_checked':True,
            'single_issue_timings':len(latency),'refit_timing_trials':len(fits)}


def nominally_equal(x,y,tol):
    return abs(x-y) <= tol


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=Path)
    parser.add_argument('repeat',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    evidence = check(args.first,args.repeat)
    write(args.output,evidence)
    print(json.dumps(evidence,indent=2))
