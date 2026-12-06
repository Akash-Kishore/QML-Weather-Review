"""Check published file digests and recompute archived primary replay scores."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_manifest():
    files = read(ROOT / 'MANIFEST.json')['files']
    for entry in files:
        target = (ROOT / entry['path']).resolve()
        if not target.is_relative_to(ROOT):
            raise ValueError('Manifest entry resolves outside this repository')
        contents = target.read_bytes()
        assert len(contents) == entry['bytes'] and sha256(contents).hexdigest() == entry['sha256'], entry['path']
    return len(files)


def verify_replay():
    replay = ROOT / 'Iowa Flood Replay'
    threshold = read(replay / 'settings.json')['stages_ft']['minor']
    saved = read(replay / 'results' / 'replay_summary.json')
    checks = 0
    with np.load(replay / 'results' / 'traces.npz', allow_pickle=False) as traces:
        observed = traces['target'] >= threshold
        below_stage = traces['current'] < threshold
        assert len(observed) == 39955 and int(observed.sum()) == 717
        for name, scenario in saved['scenarios'].items():
            available = traces[f'{name}.availability']
            for arm, score in scenario['arms'].items():
                probabilities = traces[f'{name}.{arm}.probability']
                flags = traces[f'{name}.{arm}.flag']
                np.testing.assert_array_equal(np.isfinite(probabilities), available)
                loss = np.mean((probabilities[available] - observed[available]) ** 2)
                np.testing.assert_allclose(loss, score['brier'], rtol=0, atol=1e-12)
                assert int(np.count_nonzero(flags & below_stage & ~observed)) == score['nominally_below_false_flags']
                checks += 1
    return checks


if __name__ == '__main__':
    print(f'Checked {verify_manifest()} file digests and independently recalculated {verify_replay()} archived Brier scores and flag counts.')
