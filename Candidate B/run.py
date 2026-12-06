"""Run audit, training, freeze, score and replay as separate commands."""
import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from data import digest, load_json, prepare, raw_inventory, utc_now, write_json


def inventory(root, paths):
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(set(paths))}


def validate_inventory(root, files):
    for name, expected in files.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Frozen file missing or modified: {name}')


def guard(root, cfg, command):
    usage = cfg['storage']
    current = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    if (current + usage['project_d_start_bytes'] + usage['projected_new_bytes'] >= usage['d_project_cap_bytes']
            or shutil.disk_usage(root).free < usage['projected_new_bytes']):
        raise ValueError('Projected write exceeds available storage or project limit')
    s = cfg['timing']
    cap = s['audit_hours'] if command == 'audit' else s['limit_hours']
    if command in ('audit', 'fit') and datetime.now(timezone.utc) >= datetime.fromisoformat(s['start_utc']) + timedelta(hours=cap):
        raise ValueError(f'Original-run time cap reached for {command}; use the archived replay commands for reproduction')


def environment(cfg):
    import torch
    libraries = ('numpy', 'pandas', 'scipy', 'torch', 'requests', 'matplotlib', 'threadpoolctl', 'joblib', 'scikit-learn')
    gpu_tool = shutil.which('nvidia-smi')
    gpu = None
    if gpu_tool:
        proc = subprocess.run([gpu_tool, '--query-gpu=name,memory.total,memory.free,driver_version', '--format=csv'],
                              capture_output=True, check=False, text=True)
        gpu = proc.stdout.strip()
    return dict(python=sys.version, os=platform.platform(), processor=platform.processor(), logical_cores=__import__('os').cpu_count(),
                package_versions={name: version(name) for name in libraries}, backend=cfg['backend'],
                torch_version=torch.__version__, torch_cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                gpu_report=gpu, deterministic=torch.are_deterministic_algorithms_enabled(),
                observed_intra_threads=torch.get_num_threads(), observed_interop_threads=torch.get_num_interop_threads(),
                run_utc=utc_now())


def verify_seal(root, frozen):
    path = frozen / 'seal.json'
    if digest(path) != (frozen / 'seal.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Pre-score seal digest does not match')
    seal = load_json(path)
    validate_inventory(root, seal['sha256'])
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'fit', 'seal', 'score', 'replay-fit', 'replay-score', 'verify-seal'))
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--station')
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = load_json(root / 'config.json')
    derived, frozen, results, replay = (root / cfg['paths'][part] for part in ('derived', 'frozen', 'results', 'replay'))
    guard(root, cfg, args.action)
    if args.action == 'audit':
        if args.station is None or (derived / 'station_decision.json').exists():
            parser.error('Audit requires a station and no existing station decision')
        qa = prepare(root, cfg, args.station)
        decision = dict(station_key=args.station, station_id=qa['station_id'], station_series=qa['series_id'],
                        decision_utc=utc_now(), audit_pass=not qa['audit_count_failures'],
                        eligibility={name: entry['eligible'] for name, entry in qa['splits'].items()},
                        basis='continuous archive identity, quality flags, documented history, cadence and eligible window counts')
        write_json(derived / 'station_decision.json', decision)
        print(json.dumps(decision, indent=2), flush=True)
        return
    decision = load_json(derived / 'station_decision.json')
    key = decision['station_key']
    if raw_inventory(root, cfg, key) != load_json(derived / 'raw_hashes.json'):
        raise ValueError('Raw archive differs from the audit')
    sys.path.insert(0, str(root / 'reused'))
    from model import configure, fit, select_families
    limiter = configure(cfg)
    if args.action == 'fit':
        frozen.mkdir(parents=True, exist_ok=True)
        snapshot = [*root.glob('*.py'), *root.glob('*.json'), root / 'protocol.md',
                    *derived.glob('*'), *(root / 'reused').glob('*.py')]
        write_json(frozen / 'prefit.json', dict(utc=utc_now(), sha256=inventory(root, snapshot)))
        write_json(frozen / 'environment.json', environment(cfg))
        shutil.copy2(root / 'config.json', frozen / 'resolved_config.json')
        fit(root, cfg, frozen)
        select_families(cfg, frozen)
    if args.action == 'seal':
        prefit = load_json(frozen / 'prefit.json')
        validate_inventory(root, prefit['sha256'])
        if (frozen / 'seal.json').exists():
            raise ValueError('Original pre-score seal already exists')
        expected_fits = [frozen / f'{prefix}_{seed}.{suffix}' for seed in cfg['seeds']
                         for prefix, suffix in [('base', 'pt'), ('heads', 'npz'), ('fit', 'json')]]
        files = [*expected_fits, *frozen.glob('*'), *root.glob('*.py'), *prefit['sha256'].keys()]
        paths = [path if isinstance(path, Path) else root / path for path in files]
        hashes = inventory(root, paths)
        hashes.update(raw_inventory(root, cfg, key))
        write_json(frozen / 'seal.json', dict(sealed_utc=utc_now(), station_key=key, sha256=hashes))
        (frozen / 'seal.sha256').write_text(digest(frozen / 'seal.json') + '\n', encoding='ascii')
        print('Pre-score seal', digest(frozen / 'seal.json'), flush=True)
    if args.action in ('score', 'replay-fit', 'replay-score', 'verify-seal'):
        seal = verify_seal(root, frozen)
        if seal['station_key'] != key:
            raise ValueError('Station choice differs from the pre-score seal')
        if args.action == 'replay-fit':
            fit(root, cfg, replay / 'fit', cfg['seeds'][:1])
        if args.action in ('score', 'replay-score'):
            from score import score
            destination = results if args.action == 'score' else replay / 'score'
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / 'test_access.json').open('x', encoding='utf-8') as access:
                json.dump(dict(opened_utc=utc_now(), seal_sha256=digest(frozen / 'seal.json'), command=args.action), access, indent=2)
            score(root, cfg, frozen, destination, key)
        if args.action == 'verify-seal':
            print('Pre-score seal verified', flush=True)
    limiter.restore_original_limits()


if __name__ == '__main__':
    main()
