"""Generate manuscript tables and the vector learning curve from archived artifacts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from data import load_json


def mac(name, value):
    return rf'\newcommand{{\{name}}}{{{value}}}' + '\n'


def row(*columns):
    return ' & '.join(map(str, columns)) + r' \\' + '\n'


def paired(items, label):
    return next(item for item in items if item['comparison'] == label)


def terms(result, block):
    lo, hi = result['intervals'][str(block)]
    return f'${result["mean_delta_nats"]:+.4f}$', rf'$[{lo:.4f},\ {hi:.4f}]$'


def head_label(key):
    mode, n = key.split('_')
    return mode if n == '0' else f'{mode} ({n})'


def guidance(cfg, outcome, audit, prior_root, verification, diagnostics):
    stat = cfg['statistics']
    verify_data = verification
    results = {item['name']: item for item in outcome['contrasts']}
    primary = results['primary']
    earlier = prior_root / 'results'
    context = [load_json(path) for path in (earlier/'primary_contrast.json', earlier/'iowa_city'/'primary_contrast.json')]
    pilot_root = earlier / 'proposal_pilot'
    pilot_design = load_json(pilot_root / 'design.json')
    pilot = load_json(pilot_root / 'contrasts.json')
    ungated = load_json(pilot_root / 'ungated_a' / 'contrasts.json')
    seed_text = ', '.join(f'{seed}: ${delta:+.4f}$' for seed, delta in primary['per_seed_nats'].items())
    check_max = max(seed['generated_materialized_max_abs'] for seed in diagnostics['float_checks'].values())
    values = dict(TestIssues=f'{outcome["issues"]:,}', PrimaryBudget=stat['primary_budget'],
                  ReferenceBudget=stat['reference_budget'], PrimaryBlock=stat['primary_block_days'],
                  BootstrapDraws=f'{outcome["draws"]:,}', PrimaryFamily=primary['right'].split('_')[0],
                  PrimaryEffect=terms(primary, stat['primary_block_days'])[0],
                  PrimaryInterval=terms(primary, stat['primary_block_days'])[1], SeedEffects=seed_text,
                  PrimaryMeaning={'classical':'favored the classical adapter', 'BQ':'favored BQ',
                                  'inconclusive':'included zero'}[outcome['primary_interpretation']],
                  RawCount=f'{audit["raw_rows"]:,}', QualifiedCount=f'{audit["qualified"]:,}',
                  OffGridCount=f'{audit["clean_off_fine_grid"]:,}',
                  BaseUpdates=cfg['base']['updates'], AdapterUpdates=cfg['adapter']['updates'],
                  ReplaySeed=verify_data['replay_seed'],
                  MaxOutputDifference=f'${check_max / 1e-6:.2f}\\times10^{{-6}}$',
                  PilotGate=f'${pilot_design["gate"]["delta_raw_validation_nll"]:+.4f}$',
                  PilotTolerance=f'${pilot_design["gate"]["limit_nll"]:+.2f}$',
                  PilotIssues=f'{pilot_design["issue_counts"]["test"]:,}')
    for label, source in zip(('Cedar', 'Iowa'), context):
        lo, hi = source['intervals_ft']['14']
        values[f'{label}MAE'] = f'${source["point_estimate_ft"]:+.4f}$'
        values[f'{label}MAEInterval'] = rf'$[{lo:.4f},\ {hi:.4f}]$'
    for label, item in (('PilotA', paired(ungated, 'A minus C4')), ('PilotABase', paired(ungated, 'A minus C1')),
                        ('PilotQ', paired(pilot, 'BQ minus B8')), ('PilotQBase', paired(pilot, 'BQ minus B0'))):
        lo, hi = item['interval_14d']
        values[f'{label}Effect'] = f'${item["delta_nll"]:+.4f}$'
        values[f'{label}Interval'] = rf'$[{lo:.4f},\ {hi:.4f}]$'
    return ''.join(mac(name, value) for name, value in values.items())


def tables(cfg, out, scores, averages, outcome, audit):
    (out / 'splits.tex').write_text(mac('SplitRows', ''.join(row(label, years, f'{audit["splits"][name]["eligible"]:,}') for name, label, years in (
        ('train', 'Base fitting and scaling', '2008--2017'), ('adapt', 'Adapter pool, 00:00 UTC', '2018--2019'),
        ('select', 'Selection', 'Jan--Jun 2020'), ('calibrate', 'Scale calibration', 'Jul--Dec 2020'),
        ('test', 'Test', '2021--2025')))), encoding='utf-8')
    (out / 'mean_scores.tex').write_text(mac('MeanRows', ''.join(row(item.budget, item.arm, f'{item.nll:.4f}', f'{item.mae_ft:.4f}',
                    f'{100 * item.coverage80:.1f}', f'{item.width80_ft:.3f}') for item in averages.itertuples())), encoding='utf-8')
    (out / 'seed_scores.tex').write_text(mac('SeedRows', ''.join(row(item.seed, item.budget, item.arm, f'{item.nll:.4f}', f'{item.mae_ft:.4f}',
                    f'{100 * item.coverage80:.1f}', f'{item.width80_ft:.3f}', f'{item.calibration_scale:.3f}')
                    for item in scores.itertuples())), encoding='utf-8')
    primary = cfg['statistics']['primary_block_days']
    lines = []
    for item in outcome['contrasts']:
        label = f'{head_label(item["left"])} minus {head_label(item["right"])}'
        if item['name'] == 'primary':
            label = rf'\textbf{{{label}}}'
        lines.append(row(label, *terms(item, primary)))
    (out / 'contrasts.tex').write_text(mac('ContrastRows', ''.join(lines)), encoding='utf-8')
    main = outcome['contrasts'][0]
    (out / 'sensitivity.tex').write_text(mac('SensitivityRows', ''.join(row(block, *terms(main, block)) for block in sorted(map(int, main['intervals'])))),
                                         encoding='utf-8')


def plot(cfg, out, scores, averages):
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#171923', 'axes.edgecolor': '#49505c', 'axes.axisbelow': True})
    shape = {'B0': ('#4a4a4a', 'D', ':'), 'B4': ('#31698a', '^', '--'), 'B8': ('#252638', 's', '-'), 'BQ': ('#a83839', 'o', '-.')}
    positions = {'B0': 0, 'B4': -7, 'B8': 0, 'BQ': 7}
    fig, ax = plt.subplots(figsize=(6.65, 3.3), layout='constrained')
    ax.grid(axis='y', color='#dfe2e5', linewidth=0.7)
    ax.axhline(averages.loc[averages.arm == 'B0', 'nll'].item(), color='#7a7a7a', ls=':', lw=1., zorder=1)
    handles = []
    for arm, (color, marker, style) in shape.items():
        means = averages[averages.arm == arm].sort_values('budget')
        values = scores[scores.arm == arm]
        x = means.budget + positions[arm]
        ax.plot(x, means.nll, color=color, marker=marker, linewidth=1.5, markersize=5.6, ls=style, zorder=4)
        for i, seed in enumerate(cfg['seeds']):
            group = values[values.seed == seed]
            dx = (i - (len(cfg['seeds']) - 1) / 2) * 2.2
            ax.scatter(group.budget + positions[arm] + dx, group.nll, marker=marker, facecolors='none', edgecolors=color,
                       s=23, alpha=.72, linewidths=1.0, zorder=3)
        handles.append(Line2D([0], [0], color=color, marker=marker, linestyle=style, lw=1.4, label=arm))
    ax.set(xlabel='Distinct labeled adaptation forecasts', ylabel='Calibrated mean NLL (nats)',
           xticks=[0, *cfg['budgets']], xlim=(-16, max(cfg['budgets']) + 19))
    ax.legend(handles=handles, ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.13), frameon=False, columnspacing=1.45)
    fig.savefig(out / 'adapter_learning_curve.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main(root):
    cfg = load_json(root / 'config.json')
    out, results, derived = (root / cfg['paths'][key] for key in ('manuscript', 'results', 'derived'))
    out.mkdir(exist_ok=True, parents=True)
    outcome = load_json(results / 'contrasts.json')
    verification = load_json(results / 'independent_verification.json')
    if not verification['passed']:
        raise ValueError('The numeric report requires validated predictions')
    audit_key = load_json(derived / 'station_decision.json')['station_key']
    audit = load_json(derived / f'{audit_key}_audit.json')
    scores = pd.read_csv(results / 'seed_scores.csv')
    average = pd.read_csv(results / 'mean_scores.csv')
    trial = f'BQ_{cfg["statistics"]["primary_budget"]}'
    bfamily = outcome['contrasts'][0]['right']
    flattened = average.set_index(average.arm + '_' + average.budget.astype(str))
    left, right = flattened.loc[trial], flattened.loc[bfamily]
    diagnostic = load_json(results / 'score_checks.json')
    macros = guidance(cfg, outcome, audit, root / 'evidence', verification, diagnostic)
    for name, value in [('BQPrimaryNll', f'{left.nll:.4f}'), ('ClassicPrimaryNll', f'{right.nll:.4f}'),
                        ('BQPrimaryMAE', f'{left.mae_ft:.4f}'), ('ClassicPrimaryMAE', f'{right.mae_ft:.4f}'),
                        ('BQPrimaryCover', f'{100*left.coverage80:.1f}'), ('ClassicPrimaryCover', f'{100*right.coverage80:.1f}'),
                        ('BQPrimaryWidth', f'{left.width80_ft:.3f}'), ('ClassicPrimaryWidth', f'{right.width80_ft:.3f}')]:
        macros += mac(name, f'${value}$' if not name.endswith(('Cover', 'Width', 'MAE')) else value)
    (out / 'numbers.tex').write_text(macros, encoding='utf-8')
    tables(cfg, out, scores, average, outcome, audit)
    plot(cfg, out, scores, average)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().root)
