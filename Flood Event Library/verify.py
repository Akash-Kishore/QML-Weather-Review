"""Independently check saved retrieval scores, episode evidence, and an optional repeat."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def event_truth(event):
    return set(event['observed_failure_signatures'])


def score_checks(results, events, budget):
    rankings = read(results / 'rankings.json')
    study = read(results / 'retrieval_summary.json')
    library = [events[name] for name in study['library_event_ids']]
    assert all(case['cohort'] == 'library' and not case['exclusions'] for case in library)
    assert len({case['storm_group'] for case in library}) == len(library)
    by_method = defaultdict(list)
    for row in rankings:
        query = events[row['query']]
        assert query['cohort'] in ('temporal', 'geographic') and not query['exclusions']
        eligible = [candidate for candidate in library
                    if datetime.fromisoformat(candidate['verification_end_utc']) < datetime.fromisoformat(query['anchor_utc'])
                    and candidate['storm_group'] != query['storm_group']]
        eligible_tags = {case['event_id']: event_truth(case) for case in eligible}
        assert row['eligible_count'] == len(eligible_tags)
        assert len(row['top']) == len(set(row['top'])) == budget
        assert set(row['top']).issubset(eligible_tags)
        query_tags = event_truth(query)
        recomputed_truth = {name for name, tags in eligible_tags.items() if query_tags & tags}
        assert recomputed_truth == set(row['truth'])
        assert row['per_signature_truth'] == {tag: sorted(name for name, tags in eligible_tags.items() if tag in tags)
                                                for tag in query_tags}
        by_method[(row['site'], row['method'])].append(row)
    score_checks = 0
    with (results / 'retrieval_metrics.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            queries = by_method[(row['site'], row['method'])]
            assert len({q['group'] for q in queries}) == len(queries)
            numerator, recall_sum, chance_sum, groups = 0, Fraction(0), Fraction(0), 0
            for q in queries:
                if row['signature'] == 'any_verified_signature':
                    truth = set(q['truth'])
                else:
                    truth = set(q['per_signature_truth'].get(row['signature'], []))
                if not truth:
                    continue
                hits = sum(candidate in truth for candidate in q['top'])
                numerator += hits
                recall_sum += Fraction(hits, len(truth))
                chance_sum += Fraction(len(truth), q['eligible_count'])
                groups += 1
            assert groups == int(row['queries'])
            if groups:
                expected = (Fraction(numerator, budget * groups), recall_sum / groups, chance_sum / groups)
                for name, value in zip(('precision', 'recall', 'chance_precision'), expected):
                    assert isclose(float(row[name]), float(value), abs_tol=1e-12)
                    score_checks += 1
            else:
                assert not (row['precision'] or row['recall'] or row['chance_precision'])
    paired_checks = 0
    for seed, control in study['exact_control'].items():
        direct = {(row['site'], row['query']): row['top'] for row in rankings if row['method'] == 'hqcnn_' + seed}
        exact = {(row['site'], row['query']): row['top'] for row in rankings if row['method'] == 'exact_hqcnn_' + seed}
        assert direct == exact and len(exact) == control['review_lists_checked']
        assert control['max_abs_readout_error'] < 1e-12
        paired_checks += len(exact)
    return {'ranking_lists_checked': len(rankings), 'metric_values_recalculated': score_checks,
            'exact_circuit_review_lists_independently_checked': paired_checks}


def evidence_checks(raw, library, events, config):
    manifest = read(raw / 'provenance.json')
    snapshots = [row for row in manifest['requests'] if 'path' in row and
                 (row['kind'] != 'official_event_report' or (raw / row['path']).exists())]
    for row in snapshots:
        payload = (raw / row['path']).read_bytes()
        assert sha256(payload).hexdigest() == row['gzip_sha256']
        assert sha256(gzip.decompress(payload)).hexdigest() == row['sha256']
    with gzip.open(library / 'guidance_pairs.csv.gz', 'rt', newline='', encoding='utf-8') as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            assert row['site'] == events[row['event_id']]['site']
            issue = datetime.fromisoformat(row['issued'])
            valid = datetime.fromisoformat(row['valid'])
            low, high = config['forecast_lead_hours']
            assert low * 3600 <= (valid - issue).total_seconds() <= high * 3600
            if row['observation_time']:
                observed_at = datetime.fromisoformat(row['observation_time'])
                assert abs((valid - observed_at).total_seconds()) <= config['match_observation_minutes'] * 60
                error = float(row['observed_ft']) - float(row['forecast_ft'])
                assert isclose(error, float(row['under_error_ft']), abs_tol=1e-12)
                groups[row['event_id']].append((issue, error, float(row['forecast_ft'])))
    counts = defaultdict(int)
    for event_id, event in events.items():
        pairs = groups[event_id]
        counts['paired_points_checked'] += len(pairs)
        assert len(pairs) == event['paired_rows']
        assert len({issue for issue, _, _ in pairs}) == event['paired_distinct_issues']
        threshold = event['threshold_ft']
        error_cut = threshold * config['error_threshold_fraction_of_minor']
        for name, sign in [('underforecast', 1), ('overforecast', -1)]:
            count = len({issue for issue, error, _ in pairs if sign * error >= error_cut})
            assert (count >= config['minimum_point_pairs']) == (name in event_truth(event))
            counts['error_tag_conditions_checked'] += 1
        expected_false = (event['peak_observed_ft'] is not None and event['peak_observed_ft'] < threshold
                          and event['local_coverage_fraction'] >= 0.95 and event['largest_empty_hour_bins'] <= 2
                          and any(value >= threshold for _, _, value in pairs))
        assert expected_false == ('false_guidance_signal' in event_truth(event))
        counts['false_signal_conditions_checked'] += 1
    regression = [event for event in events.values() if event['site'] == 'FODI4' and event['kind'] == 'observed_flood']
    assert len(regression) == 1 and regression[0]['peak_observed_ft'] == 17.12
    return {'pinned_snapshots_checked': len(snapshots), **counts, 'fort_dodge_crest_ft': 17.12}


def main(raw, library, results, repeat_data, repeat_results, output):
    config = read(ROOT / 'settings.json')
    events = {event['event_id']: event for event in read(library / 'events.json')}
    checks = {**score_checks(results, events, config['review_k']), **evidence_checks(raw, library, events, config)}
    gate = read(results / 'forecast_eligibility.json')
    for row in gate['eligibility_counts']:
        assert all(events[name]['kind'] == 'observed_flood' and not events[name]['exclusions'] for name in row['event_ids'])
        assert len({events[name]['storm_group'] for name in row['event_ids']}) == row['independent_positive_group_proxies']
    assert not gate['candidate_scores_generated'] and not gate['issue_time_features_used']
    checks['forecast_split_positive_group_counts_checked'] = len(gate['eligibility_counts'])
    if repeat_data and repeat_results:
        same = [(library, repeat_data, file) for file in ('events.json', 'split_record.json', 'archive_coverage.csv', 'hydrographs.npz')]
        same += [(results, repeat_results, file) for file in ('rankings.json', 'retrieval_metrics.csv', 'forecast_eligibility.json')]
        for first, second, file in same:
            assert (first / file).read_bytes() == (second / file).read_bytes(), file
        assert gzip.decompress((library / 'guidance_pairs.csv.gz').read_bytes()) == gzip.decompress((repeat_data / 'guidance_pairs.csv.gz').read_bytes())
        checks['identical_repeat_outputs_or_decompressed_tables'] = len(same) + 1
    (output or results / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'data' / 'raw')
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'library')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--repeat-data', type=Path)
    parser.add_argument('--repeat-results', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    main(args.raw, args.data, args.results, args.repeat_data, args.repeat_results, args.output)
