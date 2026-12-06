"""Build a review figure and dated case record from the saved rankings and observations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from library import RAW, ROOT, stage, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def label(event):
    date = event['anchor_utc'][:10]
    return f"{event['site']} {date}"


def tags(event):
    return ', '.join(tag.replace('_', ' ') for tag in event['observed_failure_signatures']) or 'no verified signature'


def hits(row):
    return len(set(row['truth']).intersection(row['top']))


def main(data, results):
    events = {event['event_id']: event for event in read(data / 'events.json')}
    ranks = read(results / 'rankings.json')
    primary = [row for row in ranks if row['site'] == 'DEWI4' and row['method'] == 'raw']
    scored = [row for row in primary if row['truth']]
    success = max(scored, key=hits)
    miss = min((row for row in scored if events[row['query']]['kind'] == 'observed_flood'), key=hits)
    false_signal = next(row for row in primary if 'false_guidance_signal' in row['query_signatures'])
    mixed = next(row for row in primary if {'underforecast', 'overforecast'}.issubset(row['query_signatures']))
    case_rows = [('Strong retrieval', success), ('Weak retrieval', miss), ('False guidance without a same-tag analogue', false_signal)]
    bundle = np.load(data / 'hydrographs.npz')
    tensors = dict(zip(bundle['event_ids'], bundle['tensor']))
    offsets = bundle['offsets_h']
    write_json(results / 'retrieval_examples.json', [
        {'example': title, 'query': events[row['query']], 'raw_precision_numerator': hits(row),
         'raw_review_list': [{'rank': i + 1, 'event': label(events[name]), 'event_id': name,
                              'signatures': sorted(events[name]['observed_failure_signatures']), 'shares_query_signature': name in row['truth']}
                             for i, name in enumerate(row['top'])],
         'relevant_candidates': row['truth'], 'relevant_candidates_by_signature': row['per_signature_truth'],
         'matching_fourier_seed_11_review_list': next(r['top'] for r in ranks if r['query'] == row['query'] and r['method'] == 'fourier_11')}
        for title, row in [*case_rows, ('Opposite signed errors within one episode', mixed)]])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titleweight': 'bold',
                         'axes.spines.right': False, 'axes.spines.top': False, 'axes.labelcolor': '#243443',
                         'xtick.color': '#384752', 'ytick.color': '#384752', 'axes.edgecolor': '#adb7be'})
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 10.3), layout='constrained')
    fig.suptitle('What the event library retrieves', horizontalalignment='left', x=0.015, fontsize=20, fontweight='bold')
    for ax, (title, row) in zip(axes[:2], case_rows):
        query = events[row['query']]
        color = '#096a74'
        ax.plot(offsets, tensors[row['query']][:, 0] * 100, color=color, lw=2.6, label=f"Query  •  {label(query)}")
        for name, tint, line in zip(row['top'], ('#bd4e29', '#926ca8', '#647884'), ('--', '-.', ':')):
            case = events[name]
            suffix = 'shares signature' if name in row['truth'] else 'different signature'
            ax.plot(offsets, tensors[name][:, 0] * 100, linestyle=line, color=tint, lw=1.6, label=f'{label(case)}  •  {suffix}')
        ax.axhline(0, color='#bdc7ca', lw=1, zorder=0)
        ax.axvline(0, color='#bdc7ca', lw=1, zorder=0)
        ax.set_title(f"{title} · {hits(row)} of 3 share a signature · {tags(query)}", loc='left', fontsize=12)
        ax.set(xlabel='Hours from each episode anchor', ylabel='Stage relative to minor\nthreshold (% of threshold)', xlim=(offsets.min(), offsets.max()))
        ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#e5eaec', fontsize=8, ncols=2)
        ax.grid(axis='y', color='#edf1f2', zorder=0)

    ax = axes[2]
    event = events[false_signal['query']]
    points, _ = stage(RAW / f"usgs/{event['local_usgs_site']}-{event['season']}.csv.gz")
    observed = points.loc[event['verification_start_utc']:event['verification_end_utc']]
    pairs = pd.read_csv(data / 'guidance_pairs.csv.gz')
    pairs = pairs[pairs['event_id'].eq(event['event_id'])].copy()
    pairs['valid'] = pd.to_datetime(pairs['valid'], utc=True)
    ax.plot(observed.index, observed.to_numpy(), color='#096a74', lw=2.3, label='Approved USGS stage')
    ax.scatter(pairs['valid'], pairs['forecast_ft'], color='#bd4e29', s=22, label='Archived NWS stage guidance at 18–30 h')
    ax.axhline(event['threshold_ft'], color='#647884', ls='--', lw=1.2, label='Research threshold')
    ax.set_title(f"{case_rows[2][0]} · {label(event)}", loc='left', fontsize=12)
    ax.set(xlabel='Valid time (UTC)', ylabel='Stage (ft)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d %HZ'))
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#e5eaec', fontsize=8)
    ax.grid(axis='y', color='#edf1f2', zorder=0)
    fig.savefig(results / 'retrieval_cases.png', dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'library')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    main(args.data, args.results)
