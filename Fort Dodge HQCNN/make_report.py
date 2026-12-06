"""Generate manuscript numbers, tables and vector plots from frozen outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


ARM_NAMES = {'stage_logit': 'Stage-only logistic', 'anchor': 'Boosted trees', 'raw': 'Raw patch',
             'fourier': 'Fourier patch', 'hqcnn': 'HQCNN patch', 'no_cnot': 'No-CNOT patch',
             'pool_raw': 'Raw-patch pool', 'pool_fourier': 'Fourier pool', 'pool_hqcnn': 'HQCNN pool',
             'pool_no_cnot': 'No-CNOT pool'}
BLUE = '#1D4D73'
TEAL = '#0C6962'
INK = '#242C37'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def plot_pipeline(target):
    fig, ax = plt.subplots(figsize=(7.3, 2.37), layout='constrained')
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    def box(x, y, w, h, title, detail, color):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.007,rounding_size=0.025',
                                           edgecolor=color, facecolor='white', linewidth=1.25))
        ax.text(x+w/2, y+h*0.68, title, ha='center', va='center', color=INK, weight='bold', fontsize=9)
        ax.text(x+w/2, y+h*0.29, detail, ha='center', va='center', color=INK, fontsize=7.5, linespacing=1.3)
    def arrow(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#495866', lw=1))
    box(.02,.36,.17,.28,'Gage history','Trailing 72 h\nCausal windows',BLUE)
    box(.27,.64,.25,.25,'Classical anchor','Stage, trends and maxima\nBoosted trees',BLUE)
    box(.27,.12,.25,.25,'Temporal patch branch','Six shared patch transforms\nClassical probability head',TEAL)
    box(.60,.36,.16,.28,'Probability pool','Recalibrate heads\nAverage probabilities',BLUE)
    box(.83,.36,.15,.28,'Hazard output','24 h exceedance\nReview flag',TEAL)
    for coords in [(.20,.52,.267,.765),(.20,.48,.267,.245),(.53,.765,.595,.55),(.53,.245,.595,.45),(.77,.50,.826,.50)]:
        arrow(*coords)
    ax.text(.396,.025,'Raw, Fourier, four-qubit, or no-CNOT',ha='center',va='bottom',fontsize=8,color=TEAL)
    fig.savefig(target)
    plt.close(fig)


def plot_results(data, target):
    names = ['All hourly issues', 'Issues below stage', 'Daily issues', 'Lag cohort, nominal', 'Lag cohort, delayed']
    sensitivity = data['primary_sensitivity']
    effects = [data['contrasts']['primary'], *(sensitivity[key] for key in
                ('below_stage', 'daily', 'lag_common_nominal', 'lag_common_delayed'))]
    fig, (a,b) = plt.subplots(1, 2, figsize=(8.1, 3.2), gridspec_kw={'width_ratios':[1.43,1]}, layout='constrained')
    a.axvline(0, linewidth=0.9, linestyle='--', color='#77818C')
    estimates = np.array([entry['difference'] for entry in effects])*1e3
    lo, hi = (np.array([entry['intervals']['14'] for entry in effects])*1e3).T
    rows = np.arange(len(names))
    a.errorbar(estimates, rows, xerr=[estimates-lo, hi-estimates], fmt='o', capsize=3, color=BLUE, ms=5)
    a.set_yticks(rows, names)
    a.invert_yaxis()
    a.set_xlabel(r'HQCNN $-$ Fourier pool Brier difference ($\times 10^{-3}$)')
    a.set_title('A   Paired score on the same issues',loc='left',weight='bold',fontsize=9)
    episode_arms = ['anchor', 'pool_fourier', 'pool_hqcnn']
    episode_names = [ARM_NAMES[key] for key in episode_arms]
    for i, key in enumerate(episode_arms):
        lead = [episode[key] for episode in data['episodes']]
        detected = np.array([x for x in lead if x is not None])
        if len(detected):
            unique, count = np.unique(detected, return_counts=True)
            b.scatter(unique, np.full(len(unique), i), s=22*np.sqrt(count), color=TEAL, alpha=0.8)
        b.text(29, i, f'{len(detected)}/{len(lead)}', va='center', ha='right', color=INK, fontsize=8)
    b.set_yticks(range(len(episode_arms)), episode_names)
    b.set_ylim(len(episode_arms)-0.5, -0.5)
    b.set_xticks([0, 6, 12, 18, 24])
    b.set_xlim(-0.5, 29.5)
    b.set_xlabel('Earliest flag lead (hours)')
    b.set_title('B   Lead at flood onset',loc='left',weight='bold',fontsize=9)
    for ax in (a,b):
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.savefig(target)
    plt.close(fig)


def make(args):
    data = read(args.results/'scores.json')
    fit = read(args.run/'fit.json')
    verified = read(args.results/'verification.json')
    conf = read(Path(__file__).with_name('settings.json'))
    args.manuscript.mkdir(parents=True, exist_ok=True)
    c = data['contrasts']['primary']
    ci = c['intervals']['14']
    outcome = ('favored the HQCNN pool' if ci[1] < 0 else 'favored the Fourier pool' if ci[0] > 0
               else 'did not resolve which pool had lower Brier loss')
    h, p = data['cohorts']['hourly'], data['cohorts']['below_stage']
    lag = data['cohorts']['lag_common_delayed']
    nominal = data['cohorts']['lag_common_nominal']
    low = data['primary_sensitivity']['below_stage']
    alerts = data['alerts']
    numbers = dict(Issues=f'{h["issues"]:,}', Positives=f'{h["positives"]:,}', Below=f'{p["issues"]:,}',
                   BelowPos=f'{p["positives"]:,}', EpisodeCount=str(len(data['episodes'])),
                   Outcome=outcome, StageLevel=f'{conf["threshold_ft"]:.1f}',
                   Effect=rf'$ {c["difference"]*1000:+.3f} \times 10^{{-3}} $',
                   Bounds=rf'$ [{ci[0]*1000:+.3f},\ {ci[1]*1000:+.3f}] \times 10^{{-3}} $',
                   HQBrier=f'{h["scores"]["pool_hqcnn"]["brier"]:.5f}',
                   FBrier=f'{h["scores"]["pool_fourier"]["brier"]:.5f}',
                   AnchorBrier=f'{h["scores"]["anchor"]["brier"]:.5f}',
                   NoCnotBrier=f'{h["scores"]["pool_no_cnot"]["brier"]:.5f}',
                   StageBrier=f'{h["scores"]["stage_logit"]["brier"]:.5f}',
                   BelowHQ=f'{p["scores"]["pool_hqcnn"]["brier"]:.5f}',
                   BelowFourier=f'{p["scores"]["pool_fourier"]["brier"]:.5f}',
                   BelowAnchor=f'{p["scores"]["anchor"]["brier"]:.5f}',
                   BelowEffect=rf'$ {low["difference"]*1000:+.3f} \times 10^{{-3}} $',
                   BelowCI=rf'$ [{low["intervals"]["14"][0]*1000:+.3f},\ {low["intervals"]["14"][1]*1000:+.3f}] \times 10^{{-3}} $',
                   AnchorFalse=str(alerts['anchor']['false_flags']), FourierFalse=str(alerts['pool_fourier']['false_flags']),
                   HQFalse=str(alerts['pool_hqcnn']['false_flags']),
                   StageFalse=str(alerts['stage_logit']['false_flags']), StageTrue=str(alerts['stage_logit']['true_flags']),
                   AnchorTrue=str(alerts['anchor']['true_flags']),
                   NominalAnchor=f'{nominal["scores"]["anchor"]["brier"]:.5f}',
                   LagAnchor=f'{lag["scores"]["anchor"]["brier"]:.5f}',
                   LagCount=f'{lag["issues"]:,}', DailyCount=f'{data["cohorts"]["daily"]["issues"]:,}',
                   PositiveYear=','.join(year for year,row in data['by_year'].items() if row['positives']),
                   SeedPoint=', '.join(f'{row["difference"]*1000:+.3f}' for row in data['primary_by_map_seed'].values()),
                   VerifiedArrays=str(verified['scoring_replay_arrays_equal']))
    def tex(value):
        return value.replace('%',r'\%')
    content = [rf'\newcommand{{\{key}}}{{{tex(value)}}}' for key, value in numbers.items()]
    def rows(key, entries):
        content.extend([rf'\newcommand{{\{key}}}{{%', *(' & '.join(row) + chr(92)*2 for row in entries), '}'])
    rows('DevelopmentRows', [(name.title(), years, f'{fit["partitions"][name]["issues"]:,}',
                              f'{fit["partitions"][name]["positives"]:,}') for name,years in
                             [('train','2008--2017'),('select','2018'),('calibrate','2019--2020')]] +
         [('Test','2021--2025',numbers['Issues'],numbers['Positives'])])
    rows('ScoreRows', [(ARM_NAMES[key], f'{x["brier"]:.5f}',f'{x["log_loss"]:.4f}',
                        f'{x["average_precision"]:.3f}', f'{p["scores"][key]["brier"]:.5f}')
                       for key,x in h['scores'].items()])
    rows('AlertRows', [(ARM_NAMES[key], str(x['true_flags']), str(x['false_flags']),
                        str(x['pre_crossing_detections'])) for key,x in data['alerts'].items()])
    rows('EpisodeRows', [(x['crossed_utc'][:16].replace('T',' '), str(x['eligible_issues']),
                           *(('--' if x[key] is None else f'{x[key]:g}')
                             for key in ('anchor','pool_fourier','pool_hqcnn'))) for x in data['episodes']])
    def line(name, effect, block):
        bound = effect['intervals'][str(block)]
        return (name, f'{effect["difference"]*1000:+.3f}', f'[{bound[0]*1000:+.3f}, {bound[1]*1000:+.3f}]')
    rows('ContrastRows', [line('Primary, 14 days',c,14), line('Primary, 7 days',c,7), line('Primary, 28 days',c,28),
                           *(line(name, data['contrasts'][key],14) for name,key in
                             [('Fourier pool $-$ tree anchor','fourier_pool_vs_anchor'),
                              ('HQCNN pool $-$ tree anchor','hqcnn_pool_vs_anchor'),
                              ('HQCNN pool $-$ no-CNOT pool','hqcnn_vs_no_cnot_pool'),
                              ('HQCNN pool $-$ raw-patch pool','hqcnn_vs_raw_pool'),
                              ('HQCNN patch $-$ Fourier patch','hqcnn_vs_fourier_patch')])])
    rows('SeedRows', [line(seed, effect,14) for seed,effect in data['primary_by_map_seed'].items()])
    (args.manuscript/'results.tex').write_text('\n'.join(content)+'\n', encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    plot_pipeline(args.manuscript/'pipeline.pdf')
    plot_results(data,args.manuscript/'evaluation.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('results','run','manuscript'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    make(parser.parse_args())
