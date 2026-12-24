"""Checks of this package. python -B run_checks.py          all checks
                       python -B run_checks.py quick    checksums and the numbers in the paper only
Works on a temporary copy (about 550 MB) and changes nothing here."""
import os, re, sys, glob, time, shutil, hashlib, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor
P = os.path.dirname(os.path.abspath(__file__)); quick = 'quick' in sys.argv[1:]; bad = []; t0 = time.time(); sys.stdout.reconfigure(encoding='utf-8')
def say(ok, what): print(('PASS  ' if ok else 'FAIL  ') + what + f'   ({time.time() - t0:.0f} s)', flush=True); None if ok else bad.append(what)
def parts(p): return [p] if os.path.exists(p) else sorted(glob.glob(glob.escape(p) + '.part*'))          # a file may be stored in parts
def blocks(p):
    for q in parts(p):
        with open(q, 'rb') as f: yield from iter(lambda: f.read(1 << 20), b'')
def sha(p):
    h = hashlib.sha256()
    for b in blocks(p): h.update(b)
    return h.hexdigest()
def listed(f, base): return [(m[1], os.path.join(base, m[2])) for m in re.finditer(r'(?m)^([0-9a-f]{64}) [ *](.+?)\s*$', open(f, encoding='utf-8').read())]
def run(args, cwd): r = subprocess.run([sys.executable, '-B', *args], cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}); return r.returncode, r.stdout, r.stderr
keep = lambda s: [l.rstrip() for l in s.splitlines() if l.strip() and not re.search(r'finished|^\d+ s$', l)]
PAIR = lambda s: {(a, int(b)) for a, b in re.findall(r'([+-]\d\.\d{4}) \[[^\]]*\] *(?:quantum )?(?:better )?(?:on )?(\d+)/40', s)}      # difference and number of rivers where quantum is better
def main(T):
    L = listed(f'{P}/CHECKSUMS.sha256', P); wrong = [p for h, p in L if not parts(p) or sha(p) != h]; say(not wrong, f'{len(L)} files match CHECKSUMS.sha256' + (f'; differing: {wrong[:5]}' if wrong else ''))
    E = f'{P}/experiments'; L = [x for f in sorted(glob.glob(f'{E}/*.sha256') + glob.glob(f'{E}/fresh-rivers/*.sha256')) for x in listed(f, E)]; wrong = [p for h, p in L if not parts(p) or sha(p) != h]; say(len(L) > 10 and not wrong, f'{len(L)} checksums stored before or at scoring match the rules, code and results' + (f'; differing: {wrong}' if wrong else ''))
    shutil.copytree(f'{P}/experiments', f'{T}/experiments'); shutil.copytree(f'{P}/paper', f'{T}/paper'); X = f'{T}/experiments'
    for q in glob.glob(f'{X}/**/*.part1', recursive=True):
        with open(q[:-6] + '.tmp', 'wb') as f: [f.write(b) for b in blocks(q[:-6])]
        os.replace(q[:-6] + '.tmp', q[:-6])
    read = lambda f: open(f'{E}/{f}', encoding='utf-8', errors='replace').read()
    if not quick:
        F, N = 'fresh-rivers/features.npz', 'new-rivers/new_hourly.npz'
        tables = [('Experiment 1', ['exp1_final.py', F, 'fresh-rivers/exp1', '2'], 'fresh-rivers/exp1.txt'), ('Experiment 2', ['exp2.py', N, 'new-rivers/exp2', '2'], 'new-rivers/exp2.txt'), ('Experiment 3', ['exp3.py', N, 'new-rivers/exp3', '2'], 'new-rivers/exp3.txt'),
                  ('Experiment 4', ['exp4_final.py', F, 'fresh-rivers/exp4', '2', '1500'], 'fresh-rivers/exp4.txt'), ('Experiment 5', ['exp5.py', 'cost/fit', 'cost/out', '2'], 'cost.txt'), ('Experiment 6', ['exp6.py', 'fresh-rivers/fresh_hourly.npz', 'repeat/original', 'repeat/wide', 'repeat/narrow', 'cost/fit'], 'repeat.txt')]
        with ThreadPoolExecutor(3) as pool: R = list(pool.map(lambda j: run(j[1], X), tables))
        for (n, _, f), (c, o, e) in zip(tables, R):
            a, b = keep(o), keep(read(f)); d = [x for x in zip(a, b) if x[0] != x[1]]; say(c == 0 and a == b, f'{n}: {len(b)} lines of the result table rebuilt from the saved results, identical to {f}' + ('' if a == b and c == 0 else f' -- {len(a)} against {len(b)} lines; first difference {d[:1]}; {e[-300:]}'))
        checks = [('Experiment 1', ['verify_exp1_score.py', F, 'fresh-rivers/exp1', '4']), ('Experiment 2', ['verify_exp2.py']), ('Experiment 3', ['verify_exp3.py']), ('Experiment 4', ['verify_exp4_table.py', F, 'fresh-rivers/exp4']), ('Experiment 5', ['verify_exp5_table.py', 'cost/fit', 'cost/out']), ('Experiment 6', ['verify_exp6.py']), ('averages', ['verify_averages.py'])]
        with ThreadPoolExecutor(3) as pool: R = list(pool.map(lambda j: run(j[1], X), checks))
        extra = R.pop()[1]                          # rows that the programs for experiments 1 and 6 leave out
        for (n, a), (c, o, e) in zip(checks, R): print(f'----- {n}: {a[0]}\n{o[-1500:]}\n{e[-300:]}') if 'show' in sys.argv else None; S_ = PAIR(read(dict(zip([x[0] for x in tables], [x[2] for x in tables]))[n]).split('all 80 rivers together')[0]); o += '\n'.join(l for l in extra.splitlines() if l.startswith(n.lower())); miss = S_ - PAIR(o); say(c == 0 and len(S_) > 6 and not miss, f'{n}: {a[0]} gives {len(S_ - miss)} of {len(S_)} differences and river counts of the saved table' + (f'; missing {sorted(miss)[:6]} {e[-200:]}' if miss or c else ''))
    c, o, e = run(['check_numbers.py'], f'{T}/paper'); say(c == 0, 'numbers of the paper: ' + o.strip().split('\n')[-1] + (e[-300:] if c else ''))
if __name__ == '__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as T: main(T)
    print('\nall checks passed' if not bad else f'\n{len(bad)} CHECKS FAILED'); sys.exit(bool(bad))
