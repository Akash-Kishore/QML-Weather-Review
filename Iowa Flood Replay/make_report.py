"""Build vector figures, the local replay payload and TeX from archived outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from replay import ARMS, ROOT, read


NAMES = {'stage_logit':'Stage logistic','anchor':'Boosted trees','pool_fourier':'Fourier pool',
         'pool_hqcnn':'HQCNN pool','pool_no_cnot':'No-CNOT pool'}
NOMINAL = ('anchor','pool_fourier','pool_hqcnn')
COLORS = dict(anchor='#1C5270', pool_fourier='#9A4F19', pool_hqcnn='#77489E', pool_no_cnot='#008570',stage_logit='#626C79')
CONDS = {'nominal':'Nominal','delay_1h':'Delay 1 h','delay_3h':'Delay 3 h','dropout_8h':'8 h outage',
         'noise_015ft':'Noise 0.15 ft','bias_plus_025ft':'Bias +0.25 ft','bias_minus_025ft':'Bias −0.25 ft'}


def range_str(values, digits=2):
    values = list(values)
    lo, hi = min(values), max(values)
    return f'{lo:.{digits}f}' if lo == hi else f'{lo:.{digits}f}--{hi:.{digits}f}'


def by_condition(data, scenario):
    return [value for value in data['scenarios'].values() if value['scenario'] == scenario]


def figure_event(results, traces, cfg, path):
    fig,(a,b) = plt.subplots(2,1,figsize=(8.4,5.4),layout='constrained')
    on = pd.Timestamp(results['event']['onsets'][0])
    start,end = pd.to_datetime([results['event']['start_utc'],results['event']['end_utc']],utc=True)
    timestamps = pd.to_datetime(traces['stage_event_utc'],utc=True)
    it = pd.to_datetime(traces['issue'][traces['event_mask']],utc=True)
    a.plot(timestamps,traces['stage_event'],color='#17394E',lw=1.5)
    for name,level in cfg['stages_ft'].items():
        a.axhline(level,color='#8393A2',lw=.65,ls='--')
        label_offset = {'major':.34,'moderate':-.28}.get(name,.13)
        a.text(end-pd.Timedelta(hours=2),level+label_offset,f'{name.capitalize()} {level:g} ft',ha='right',fontsize=8,color='#546575')
    a.text(pd.Timestamp(results['event']['crest_utc'])+pd.Timedelta(hours=3),results['event']['crest_ft']+.48,
           f'{results["event"]["crest_ft"]:.2f} ft crest',color='#17394E',fontsize=8)
    a.set(ylim=(0,19.5), xlim=(start,end), ylabel='Observed gage height (ft)')
    a.set_title('A  Fort Dodge hydrograph',loc='left',weight='bold',fontsize=10)
    mask = traces['event_mask']
    for key in NOMINAL:
        p = traces[f'nominal.{key}.probability'][mask]
        b.plot(it,p,color=COLORS[key],label=NAMES[key],lw=1.4)
        lead = results['scenarios']['nominal']['event'][key]['onsets'][0]['lead_hours']
        first = on-pd.Timedelta(hours=lead)
        i = np.flatnonzero(it == first)[0]
        b.scatter(first,p[i],color=COLORS[key],s=27,marker='^',zorder=4)
    b.set(xlim=(on-pd.Timedelta(hours=26),on+pd.Timedelta(hours=14)),ylim=(-.03,1.04),
          ylabel='Probability of minor stage',xlabel='Issue time (UTC)')
    b.set_title('B  Probability and first pre-onset review flag',loc='left',weight='bold',fontsize=10)
    for ax in (a,b):
        ax.axvline(on,color='#A54D57',lw=.9,ls=':')
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
    a.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    b.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    b.xaxis.set_major_formatter(mdates.DateFormatter('%b %d %H:%M'))
    b.legend(loc='upper left',frameon=False,fontsize=8,ncol=3)
    fig.savefig(path)
    plt.close(fig)


def figure_stress(data, timing, path):
    fig,(a,b) = plt.subplots(1,2,figsize=(8.5,3.35),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
    for model,shift in zip(NOMINAL,[-.19,0,.19]):
        values = [np.array([v['arms'][model]['brier']*1000 for v in by_condition(data,cond)]) for cond in CONDS]
        mid = np.array([np.median(x) for x in values])
        lo,hi = [np.array([stat(x) for x in values]) for stat in (np.min,np.max)]
        a.errorbar(mid,np.arange(len(CONDS))+shift,xerr=[mid-lo,hi-mid], fmt='o', color=COLORS[model],
                   capsize=2.5, label=NAMES[model], markersize=4)
    a.set_yticks(np.arange(len(CONDS)),list(CONDS.values()))
    a.set_ylim(len(CONDS)-.42,-.42)
    a.set(xlabel=r'Brier loss ($\times 10^{-3}$)')
    a.legend(loc='lower center', bbox_to_anchor=(.53,-.33), frameon=False,fontsize=7.7,ncol=3)
    a.set_title('A  Probability error under telemetry stress',loc='left',fontsize=9,weight='bold')
    for i,k in enumerate(ARMS):
        vals = timing['warmed_ms'][k]
        b.hlines(i,vals['median'],vals['p95'],color=COLORS[k],lw=2)
        b.plot(vals['median'],i,'o',color=COLORS[k],ms=4.5)
    b.set_yticks(np.arange(len(ARMS)),[NAMES[x] for x in ARMS])
    b.set_ylim(len(ARMS)-.5,-.5)
    b.set_xlabel('Time per issue (ms)')
    b.set_title('B  Warm CPU decision time',loc='left',fontsize=9,weight='bold')
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.savefig(path)
    plt.close(fig)


def dashboard(data, traces, cfg, destination):
    def floats(array):
        return [round(float(i),8) if np.isfinite(i) else None for i in array]
    event = traces['event_mask']
    payload = {'issues':pd.to_datetime(traces['issue'][event],utc=True).strftime('%Y-%m-%d %H:%M').tolist(),
               'truth':floats(traces['current'][event]), 'target':floats(traces['target'][event]),
               'onset':data['event']['onsets'][0], 'crest':data['event']['crest_ft'], 'levels':cfg['stages_ft'],
               'labels':NAMES, 'colors':COLORS,'scenarios':{}}
    for key, value in data['scenarios'].items():
        payload['scenarios'][key] = {'title':CONDS[value['scenario']] + (f' · seed {value["seed"]}' if value['seed'] else ''),
                                     'latest':floats(traces[f'{key}.latest'][event]),
                                     'age':traces[f'{key}.age'][event].tolist(),
                                     'availability':traces[f'{key}.availability'][event].tolist(),
                                     'predictions':{arm:floats(traces[f'{key}.{arm}.probability'][event]) for arm in ARMS},
                                     'flags':{arm:traces[f'{key}.{arm}.flag'][event].tolist() for arm in ARMS}}
    template = (ROOT/'dashboard.html').read_text(encoding='utf-8')
    destination.write_text(template.replace('__REPLAY_DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False)),encoding='utf-8')


def report(results, manuscript, viewer):
    cfg = read(ROOT/'settings.json')
    proto = (ROOT/cfg['prototype']).resolve()
    fit = read(proto/'fitted'/'fit.json')
    origin = read(proto/'results'/'scores.json')
    data, timing = [read(results/name) for name in ('replay_summary.json','timing_summary.json')]
    event = data['event']
    nominal = data['scenarios']['nominal']['arms']
    june = data['scenarios']['nominal']['event']
    test = nominal['anchor']
    noise = by_condition(data,'noise_015ft')
    drop = by_condition(data,'dropout_8h')
    shots = data['shot_sensitivity'].values()
    fit_times = pd.read_csv(results/'fit_time.csv').pivot(index='run',columns='branch',values='total_s')
    def loss(key):
        return f'{nominal[key]["brier"]:.5f}'
    def lead(key):
        return f'{june[key]["onsets"][0]["lead_hours"]:g}'
    def wall(key):
        return f'{timing["warmed_ms"][key]["median"]:.2f}'
    comparison = origin['contrasts']['primary']
    c_low,c_high = comparison['intervals']['14']
    bias = data['scenarios']['bias_minus_025ft']['arms']['pool_hqcnn']
    macro = dict(CleanTree=loss('anchor'), CleanFourier=loss('pool_fourier'), CleanQuantum=loss('pool_hqcnn'),
                 JuneTree=lead('anchor'), JuneFourier=lead('pool_fourier'), JuneQuantum=lead('pool_hqcnn'),
                 FalseTree=str(test['nominally_below_false_flags']), FalseQuantum=str(nominal['pool_hqcnn']['nominally_below_false_flags']),
                 WallTree=wall('anchor'), WallFourier=wall('pool_fourier'), WallQuantum=wall('pool_hqcnn'),
                 Crest=f'{event["crest_ft"]:.2f}', CrestUtc=event['crest_utc'][:16].replace('T',' '),
                 TestCount=f'{test["issues"]:,}',TestPos=f'{test["positives"]:,}',BelowPos=f'{origin["cohorts"]["below_stage"]["positives"]:,}',
                 EventCount=str(event['issues']),LagQuantum=f'{data["scenarios"]["delay_3h"]["event"]["pool_hqcnn"]["onsets"][0]["lead_hours"]:g}',
                 NoiseLead=range_str(v['event']['pool_hqcnn']['onsets'][0]['lead_hours'] for v in noise),
                 NoiseQFalse=range_str((v['arms']['pool_hqcnn']['nominally_below_false_flags'] for v in noise),0),
                 NoiseTFalse=range_str((v['arms']['anchor']['nominally_below_false_flags'] for v in noise),0),
                 OutageAvailability=range_str((100*v['arms']['anchor']['available']/test['issues'] for v in drop),1)+r'\%',
                 BiasBefore=f'{bias["brier"]:.5f}',BiasAfter=f'{bias["adaptation"]["brier"]:.5f}',
                 ShotLow=range_str((v['mean_abs_probability_shift'] for v in shots if v['shots']==cfg['shots_per_basis'][0]),4),
                 ShotHigh=range_str((v['mean_abs_probability_shift'] for v in shots if v['shots']==cfg['shots_per_basis'][-1]),4),
                 PrimaryDelta=f'${comparison["difference"]:+.6f}$',PrimaryCI=f'$[{c_low:+.6f}, {c_high:+.6f}]$')
    content = [rf'\newcommand{{\{key}}}{{{value}}}' for key,value in macro.items()]
    def rows(key, values):
        content.extend([rf'\newcommand{{\{key}}}{{%', *(' & '.join(row)+chr(92)*2 for row in values), '}'])
    def n_fmt(row, issues='issues', positives='positives'):
        return f'{row[issues]:,}',f'{row[positives]:,}'
    rows('SplitRows', [(label,years,*n_fmt(fit['partitions'][key])) for label,years,key in
                       [('Model fitting','2008--2017','train'),('Model selection','2018','select'),('Recalibration','2019--2020','calibrate')]] +
         [('Full test','2021--2025',*n_fmt(test)), ('Disaster replay','20 June--3 July 2024',*n_fmt(june['anchor']))])
    rows('AccuracyRows', [(NAMES[key],loss(key),f'{x["log_loss"]:.4f}',f'{x["average_precision"]:.3f}',
                            f'{june[key]["brier"]:.4f}', lead(key), str(x['nominally_below_false_flags'])) for key,x in nominal.items()])
    rows('StageRows', [(name.title(),x['first_crossing_utc'][:16].replace('T',' '),f'{cfg["stages_ft"][name]:g}',
                        f'{x["hours_on_native_grid"]:g}') for name,x in event['stage_levels'].items()])
    rows('StressRows', [(COND.replace('−','-'),range_str((100*v['arms']['anchor']['available']/test['issues'] for v in by_condition(data,cond)),1),
                         *(range_str((1000*v['arms'][key]['brier'] for v in by_condition(data,cond)),3) for key in NOMINAL))
                        for cond,COND in CONDS.items()])
    branch_for = {'pool_fourier':'fourier','pool_hqcnn':'hqcnn','pool_no_cnot':'no_cnot'}
    refits = {key: fit_times[key] if key not in branch_for else fit_times.anchor+fit_times[branch_for[key]] for key in ARMS}
    rows('TimingRows', [(NAMES[key],f'{refits[key].median():.3f}',wall(key),f'{timing["warmed_ms"][key]["p95"]:.2f}') for key in ARMS])
    (manuscript/'numbers.tex').write_text('\n'.join(content)+'\n', encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    with np.load(results/'traces.npz') as traces:
        figure_event(data,traces,cfg,manuscript/'flood_replay.pdf')
        figure_stress(data,timing,manuscript/'robustness.pdf')
        dashboard(data,traces,cfg,viewer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('results','manuscript','viewer'):
        parser.add_argument(f'--{key}',required=True,type=Path)
    args = parser.parse_args()
    report(args.results,args.manuscript,args.viewer)
