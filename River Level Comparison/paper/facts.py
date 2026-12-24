"""Every number the paper may use. Nothing is typed from memory:
- results are recomputed from the saved arrays and must also reproduce the line printed by the locked scoring program;
- design values must appear, word for word, in the rules or code that ran;
- published values must appear, word for word, in the text of the source paper (needs the folder sources; without it they are only read from published.json).
python -B facts.py   prints all entries and stops at the first one that cannot be confirmed."""
import os, re, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, '..', 'experiments'); SRC = os.path.join(HERE, 'sources')
sys.path.insert(0, X)
from series import boot, label
F = {}
def put(k, v, src): assert k not in F, k; F[k] = (v, src)
_cache = {}
def text(p):
    if p not in _cache: _cache[p] = open(p, encoding='utf-8', errors='replace').read()
    return _cache[p]
sq = lambda s: re.sub(r'\s+', ' ', s)
def line(path, s):
    assert sq(s) in sq(text(os.path.join(X, path))), f'not in {path}: {s}'
def comp(k, d, lo, hi, w, n, lab, src):
    put(k + '.d', d, src); put(k + '.lo', lo, src); put(k + '.hi', hi, src); put(k + '.w', w, src); put(k + '.n', n, src); put(k + '.worse', n - w, src)
    if lab: put(k + '.label', lab, src)

# ---------------------------------------------------------------- experiment 1
KS = ['q', 'noent', 'rbf', 'logit', 'trees', 'level', 'trend', 'shots']; NM = ['quantum', 'no-entangle', 'rbf', 'logistic', 'trees', 'level now', 'level + trend', 'quantum, 1,000 shots']
def exp1():
    p = 'fresh-rivers/exp1.txt'; nt = None
    for s in (50, 100, 250, 1000):
        z = np.load(f'{X}/fresh-rivers/exp1/summary_{s}.npz'); M, B = z['ap'], z['boot']; n = len(M); H = []; src = f'experiments/{p}, {s} cases'
        for j in range(M.shape[1]):
            k = f'e1.{s}.{KS[j]}'; put(k, M[:, j].mean(), src)
            if j:
                lo, hi = np.quantile(B[:, 0] - B[:, j], [.025, .975]); w = int((M[:, 0] > M[:, j]).sum()); d = M[:, 0].mean() - M[:, j].mean(); comp(k, d, lo, hi, w, n, None, src)
                line(p, f'{NM[j]} {M[:, j].mean():.4f} quantum minus this {d:+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n}')
                if j < 7: H.append((lo, hi, w))
        lab = 'HELPS' if all(l > 0 and w >= .75 * n for l, h, w in H) else 'HURTS' if any(h < 0 and n - w >= .75 * n for l, h, w in H) else 'NO CLEAR DIFFERENCE'; put(f'e1.{s}.label', lab, src)
        t = text(f'{X}/{p}').split(f'=== {s} labelled')[1].split('===')[0]; assert f'label: {lab}' in t
        J = [np.load(f'{X}/fresh-rivers/exp1/{r}_{s}.npz') for r in z['rivers']]; put(f'e1.{s}.pos', float(np.mean([j['npos'] for j in J])), src); put(f'e1.{s}.few', int(sum(int(j['npos']) < s // 2 for j in J)), src)
        if nt is None: nt = sum(int(j['ntest']) for j in J)
    T4 = ('noent', 'rbf', 'logit', 'trees')
    for nm, f in (('lead', 'd'), ('wins', 'w')): v = [F[f'e1.100.{k}.{f}'][0] for k in T4]; put(f'e1.{nm}.min', min(v), 'four trained controls at 100 cases'); put(f'e1.{nm}.max', max(v), 'four trained controls at 100 cases')
    v = [F[f'e1.{s}.noent.d'][0] for s in (50, 100, 250, 1000)]; put('e1.ent.min', min(v), 'four sizes'); put('e1.ent.max', max(v), 'four sizes')
    assert all(F[f'e1.{s}.{k}.lo'][0] < 0 < F[f'e1.{s}.{k}.hi'][0] for s in (50, 100, 250) for k in T4) and all(F[f'e1.{s}.noent.lo'][0] < 0 for s in (50, 100, 250, 1000))       # statements made in Sect. 5.1
    assert all(F[f'e1.{s}.trend'][0] > F[f'e1.{s}.{k}'][0] for s in (50, 100, 250) for k in ('q',) + T4) and max(('q',) + T4, key=lambda k: F[f'e1.1000.{k}'][0]) == 'trees'
    put('e1.rows', nt, 'fresh-rivers/exp1/*.npz ntest'); Z = np.load(f'{X}/fresh-rivers/features.npz'); ev = 0; R = [k[:-5] for k in Z.files if k.endswith('_high')]; pos = []
    for r in R:
        A, zz, sp, t, h = [Z[f'{r}_{k}'] for k in ('X', 'z', 'split', 't', 'high')]; m = (sp == 2) & (A[:, 0] < h); q = t[m & (zz >= h)]; ev += int((np.diff(q) > 72).sum() + (len(q) > 0)); pos.append((zz[m] >= h).mean())
    put('e1.events', ev, 'fresh-rivers/features.npz, separate events in test years'); put('e1.posshare', float(np.mean(pos)), 'fresh-rivers/features.npz, share of positive test cases, mean over rivers')
    put('e1.posmin', float(np.min(pos)), 'fresh-rivers/features.npz'); put('e1.posmax', float(np.max(pos)), 'fresh-rivers/features.npz'); put('e1.shotruns', 100 * 1000, 'size 100 x 1,000 measurements per kernel entry')

# ---------------------------------------------------------------- experiment 4
def exp4():
    p = 'fresh-rivers/exp4.txt'; T = text(f'{X}/{p}'); num = r'([+-]?\d+\.\d+)'
    from exp4_final import CFG, KINDS, met, S
    R = [k[:-5] for k in np.load(f'{X}/fresh-rivers/features.npz').files if k.endswith('_high')]; O = {(n, k, c): dict(np.load(f'{X}/fresh-rivers/exp4/{n}_{k}_{c}.npz')) for n in R for k in KINDS for c in range(4)}
    ch = {(n, k): min(range(4), key=lambda c: O[n, k, c]['val'].mean()) for n in R for k in KINDS}; full = np.arange(S); A = np.array([[met(O[n, k, ch[n, k]] if u else O[n, k, 0], full) for k, u in (('quantum', 1), ('no-entangle', 1), ('network', 1), ('network', 0))] for n in R]); n = len(R)
    put('e4.jobs', len(O), 'fresh-rivers/exp4/*.npz'); ALL4 = T.split('every setting:')[1]
    for k in KINDS:
        for c in range(4):
            v = np.mean([met(O[r, k, c], full) + (O[r, k, c]['train'].mean(), O[r, k, c]['val'].mean()) for r in R], 0); m = re.search(rf'{re.escape(k)} {re.escape(str(CFG[k][c]))} \[([^\]]*)\]', ALL4); assert np.abs(np.array(m[1].split(), float) - v).max() < 6e-5, (k, c); times = sum(ch[r, k] == c for r in R); assert f'"{CFG[k][c]}": {times}' in T, (k, c)
            [put(f'e4.set.{k}.{c}.{s}', x, p) for s, x in zip(('imp', 'pred', 'r2', 'train', 'val'), v)]; put(f'e4.set.{k}.{c}.n', times, p)
    for q, (name, head) in enumerate((('imp', 'spread in input importance'), ('pred', 'spread in predictions'), ('r2', 'R2 (higher'))):
        B = T.split(head)[1].split('label: '); lab = B[1].split('\n')[0]; put(f'e4.{name}.label', lab, p)
        for j, (k, nm) in enumerate((('q', 'quantum'), ('noent', 'no-entangle'), ('net', 'network'), ('free', 'network, no penalty'))):
            v = A[:, j, q].mean(); put(f'e4.{name}.{k}', v, p)
            if j == 0: line(p, f'{nm} {v:.4f}'); continue
            w = int(((A[:, 0, q] - A[:, j, q]) * (1 if q < 2 else -1) < 0).sum()); d = A[:, 0, q].mean() - A[:, j, q].mean(); m = re.search(rf'{re.escape(nm)}\s+{v:.4f}\s+quantum minus this \{d:+.4f} \[{num},{num}\] quantum better {w}/{n}', B[0]); assert m, (name, k); comp(f'e4.{name}.{k}', d, float(m[1]), float(m[2]), w, n, None, p)

# ---------------------------------------------------------------- experiment 2
NAMES = ['quantum 2', 'quantum 3', 'quantum 4', 'classical 2', 'classical 3', 'classical 4', 'classical 5']
sid = lambda c: {'quantum': 'q', 'classical': 'c'}[c.split()[0]] + c.split()[1]
def exp2():
    p = 'new-rivers/exp2.txt'; R = [k[:-3] for k in np.load(f'{X}/new-rivers/new_hourly.npz').files if k.endswith('_t0')]; O = [dict(np.load(f'{X}/new-rivers/exp2/{r}.npz')) for r in R]; bq = [int(o['val'][:3].min(1).argmin()) for o in O]
    V = [np.c_[o['best'], o['chain'], o['best'][:, q], o['mean']] for o, q in zip(O, bq)]; M = np.array([v.mean(0) for v in V]); B = boot([np.c_[v, o['noisy'].transpose(2, 0, 1).reshape(len(v), -1)] for v, o in zip(V, O)], [o['blocks'] for o in O]); n = len(R); col = NAMES + ['chain', 'best quantum']
    put('e2.windows', sum(map(len, V)), p)
    for i, c in enumerate(col): k = sid(c) if i < 7 else {'chain': 'chain', 'best quantum': 'best'}[c]; put(f'e2.{k}', M[:, i].mean(), p); line(p, f'{c} {M[:, i].mean():.4f}'); (put(f'e2.{k}.mean20', M[:, 9 + i].mean(), p) if i < 7 else None)
    put('e2.gapbest5', M[:, col.index('best quantum')].mean() - M[:, 6].mean(), p)
    Y = np.mean([o['noisy'].mean(2) for o in O], 0); assert Y.shape == (7, 4); line(p, 'noise per step, best start, not retrained: 1% 5% 10% 20%')
    for i, c in enumerate(NAMES): line(p, f'{c} {M[:, i].mean():.4f} | ' + ' '.join(f'{y:.4f}' for y in Y[i])); [put(f'e2.noise.{sid(c)}.{e}', Y[i, j], p) for j, e in enumerate((1, 5, 10, 20))]
    d5 = M[:, 6] - M[:, 7]; put('e2.c5chain', d5.mean(), p); put('e2.size4', sum(q == 2 for q in bq), p)
    for a, b, k in [(f'quantum {d}', f'classical {d}', f'e2.A{d}') for d in (2, 3, 4)] + [(f'quantum {d}', f'classical {d + 1}', f'e2.B{d}') for d in (2, 3, 4)] + [('best quantum', 'chain', 'e2.C')]:
        i, j = col.index(a), col.index(b); d = M[:, i] - M[:, j]; lo, hi = np.quantile(B[:, i] - B[:, j], [.025, .975]); w = int((d < 0).sum()); lab = label(1, [d.mean()], [lo], [hi], [w], n); comp(k, d.mean(), lo, hi, w, n, lab, p); line(p, f'{a} minus {b} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n} {lab}')

# ---------------------------------------------------------------- experiment 3
VAR = ['no extra data', 'extra: quantum 3', 'extra: classical 3', 'extra: classical 4', 'extra: repeated real', 'correct: quantum 3', 'correct: classical 3', 'correct: classical 4', 'correct: last 8 changes']; VK = ['none', 'xq3', 'xc3', 'xc4', 'xreal', 'fq3', 'fc3', 'fc4', 'flast']
def exp3():
    p = 'new-rivers/exp3.txt'; T = text(f'{X}/{p}'); R = [k[:-3] for k in np.load(f'{X}/new-rivers/new_hourly.npz').files if k.endswith('_t0')]; D = {(r, y): dict(np.load(f'{X}/new-rivers/exp3/{r}_{y}.npz')) for r in R for y in range(2021, 2025)}
    share = np.array([sum(D[r, y]['err'].sum(0) for y in range(2021, 2025)) / sum(D[r, y]['zero'].sum() for y in range(2021, 2025)) for r in R]); top = np.array([sum(D[r, y]['err_top'].sum(0) for y in range(2021, 2025)) / sum(D[r, y]['zero_top'].sum() for y in range(2021, 2025)) for r in R]); n = len(R)
    put('e3.riveryears', len(D), p); put('e3.hours', int(sum(d['n'].sum() for d in D.values())), 'new-rivers/exp3/*.npz')
    for i, (v, k) in enumerate(zip(VAR, VK)): put(f'e3.{k}', share[:, i].mean(), p); put(f'e3.{k}.top', top[:, i].mean(), p); line(p, f'{v} {share[:, i].mean():.4f} | {top[:, i].mean():.4f}')
    for v, k in zip(VAR, VK): m = re.search(rf'{re.escape(v)}\s+[\d.]+ \| [\d.]+ \| ([\d.]+) \| ([\d.]+)', T); put(f'e3.{k}.change', float(m[1]), p); put(f'e3.{k}.spread', float(m[2]), p)
    assert all(F[f'e3.{k}'][0] > F['e3.none'][0] for k in VK[1:]) and min(VK, key=lambda k: F[f'e3.{k}.top'][0]) == 'xreal'       # statements made in Sect. 5.3
    num = r'([+-]\d+\.\d+)'
    for part, q, cs in (('a', 1, (0, 2, 3, 4)), ('b', 5, (0, 6, 7, 8))):
        b = T.split(f'\n3{part} ')[1].split('label: '); put(f'e3.{part}.label', b[1].split('\n')[0], p)
        for c in cs:
            d = share[:, q] - share[:, c]; w = int((d < 0).sum()); dt = (top[:, q] - top[:, c]).mean(); m = re.search(rf'minus {re.escape(VAR[c])}\s+\{d.mean():+.4f} \[{num}, {num}\] better on {w}/{n}\s+\| large rises \{dt:+.4f} \[{num}, {num}\]', b[0]); assert m, VAR[c]
            comp(f'e3.{part}.{VK[c]}', d.mean(), float(m[1]), float(m[2]), w, n, None, p); put(f'e3.{part}.{VK[c]}.top.d', dt, p); put(f'e3.{part}.{VK[c]}.top.lo', float(m[3]), p); put(f'e3.{part}.{VK[c]}.top.hi', float(m[4]), p)

# ---------------------------------------------------------------- experiment 5
def exp5():
    p = 'cost.txt'; z = np.load(f'{X}/cost/summary.npz'); M, B, col = z['M'], z['B'], list(z['col']); n = len(M); at = col.index
    def row(k, q, c, head):
        d = M[:, at(q)] - M[:, at(c)]; lo, hi = np.quantile(B[:, at(q)] - B[:, at(c)], [.025, .975]); w = int((d < 0).sum()); lab = label(1, [d.mean()], [lo], [hi], [w], n); comp(k, d.mean(), lo, hi, w, n, lab, p); put(k, M[:, at(q)].mean(), p)
        line(p, f'{head} {M[:, at(q)].mean():.4f} against {M[:, at(c)].mean():.4f} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n} {lab}')
    for c in ('classical 9', 'classical 16'): put('e5.' + sid(c), M[:, at('full ' + c)].mean(), p)
    for q, c in ((2, 4), (3, 9), (4, 16)): row(f'e5.D{q}', f'full quantum {q}', f'full classical {c}', f'quantum {q} against classical {c} ({q * q - 1} numbers each):')
    SH = {'no error': 'none', 'e=0.0003': 'e0003', 'e=0.001': 'e001', 'e=0.003': 'e003', 'e=0.01': 'e01', 'e=0.03': 'e03', 'ion trap': 'ion', 'superconducting good': 'good', 'superconducting poor': 'poor'}
    O = [dict(np.load(f'{X}/cost/out/{r}.npz')) for r in z['rivers']]; best = {}
    for q in (2, 3, 4):
        for s, k in SH.items(): row(f'e5.N{q}.{k}', f'noise {q} {s}', f'full classical {q}', s)
        for s in ('no error', 'ion trap', 'superconducting good'):
            k0 = f'e5.R{q}.{SH[s]}'; first = None
            for e in range(2, 8):
                r = 10 ** e; row(f'{k0}.{e}', f'runs {q} {s} {r}', f'full classical {q}', f'{r:,d} runs'); I = np.array([o[f'info {q} {s} {r}'] for o in O]); put(f'{k0}.{e}.steps', I[:, 0].mean(), p); put(f'{k0}.{e}.kept', float(np.median(I[:, 2])), p); put(f'{k0}.{e}.nokeep', I[:, 3].mean(), p)
                line(p, f'steps replayed {I[:, 0].mean():.1f} ({I[:, 0].min():.0f}-{I[:, 0].max():.0f}), kept runs (median) {np.median(I[:, 2]):.0f}, forecasts with none kept {I[:, 3].mean():.1%}')
                if first is None and F[f'{k0}.{e}.label'][0] == 'HELPS': first = r
                # lower limit of device time on a superconducting processor: per step two readings, two feedback decisions and the two-qubit gates, shortest published durations
                gates = {2: 2, 3: 10, 4: 10}[q]; ns = 2 * 1560 + 2 * 500 + gates * 68; put(f'{k0}.{e}.seconds', float(np.mean((I[:, 0] + 1) * r * ns * 1e-9)), 'runs x (steps replayed + 1) x shortest published times in arXiv:2604.25863, Table I and Sect. III-A')
            put(f'{k0}.first', first, p)
    put('e5.stepns', 2 * 1560 + 2 * 500 + 2 * 68, 'sum of shortest published times, 2-state circuit'); T = text(f'{X}/cost-time.txt')
    for m in re.finditer(r'(quantum|classical) (\d+)\s+stored numbers\s+(\d+), multiplications per step\s+(\d+),\s+([\d.]+) nanoseconds', T): k = m[1][0] + m[2]; put(f'e5.time.{k}', float(m[5]), 'cost-time.txt'); put(f'e5.store.{k}', int(m[3]), 'cost-time.txt'); put(f'e5.mult.{k}', int(m[4]), 'cost-time.txt')
    for m in re.finditer(r'(quantum|classical) (\d): (\d+) s to train 20 starts', T): put(f'e5.train.{m[1][0]}{m[2]}', int(m[3]), 'cost-time.txt')
    for m in re.finditer(r'(\d) states: direct circuit (\d) qubits, two-qubit gates (\d+) .*? measure-and-adapt (\d) qubits, (\d+) two-qubit gates, (\d) readings', text(f'{X}/cost-circuits.txt')): [put(f'e5.circ{m[1]}.{k}', int(v), 'cost-circuits.txt') for k, v in zip(('dq', 'dg', 'mq', 'mg', 'read'), m.groups()[1:])]
    L = lambda k: F[k + '.label'][0]; H, W, N = 'HELPS', 'HURTS', 'NO CLEAR DIFFERENCE'       # statements made in Sect. 5.4
    assert [L(f'e5.N2.{k}') for k in ('e0003', 'e001', 'e003', 'e01', 'e03')] == [H, H, H, N, W] and all([L(f'e5.N{q}.{k}') for k in ('e0003', 'e001', 'ion', 'e003', 'good')] == [H, H, H, N, N] for q in (3, 4))
    assert [F[f'e5.R{q}.{s}.first'][0] for q in (2, 3, 4) for s in ('none', 'ion', 'good')] == [10**6, 10**7, 10**7, 10**7, 10**7, None, None, None, None] and all(L(f'e5.D{q}') == W for q in (2, 3, 4))
    n84 = sum(1 for k in F if k.startswith('e5.') and k.endswith('.label')); put('e5.labels', n84, 'count of labels in cost.txt')

# ---------------------------------------------------------------- experiment 6 (only when finished)
def exp6():
    p = 'repeat.txt'
    if not os.path.exists(f'{X}/{p}') or 'by river' not in text(f'{X}/{p}'): print('experiment 6 not finished: its numbers are not available yet'); return
    T = text(f'{X}/{p}'); num = r'([+-]?\d+\.\d+)'; ID = NAMES + ['classical 9', 'classical 16']; R = sorted({os.path.basename(f)[:-6] for f in glob.glob(f'{X}/repeat/original/*_0.npz')}); n = len(R)
    put('e6.windows', int(re.search(r'(\d+) test windows', T)[1]), p)
    def group(d, names, key, sect, pairs, fld='test'):
        O = [{k: np.load(f'{X}/repeat/{d}/{r}_{ID.index(k)}.npz') for k in names} for r in R]; V = [np.stack([o[k][fld] for k in names], 1) for o in O]; M = np.array([v.mean(0) for v in V]); B = boot(V, [o[names[0]]['blocks'] for o in O])
        for k in names: put(f'{key}.{sid(k)}', M[:, names.index(k)].mean(), p)
        for a, b, k in pairs: i, j = names.index(a), names.index(b); dd = M[:, i] - M[:, j]; lo, hi = np.quantile(B[:, i] - B[:, j], [.025, .975]); w = int((dd < 0).sum()); lab = label(1, [dd.mean()], [lo], [hi], [w], n); comp(f'{key}.{k}', dd.mean(), lo, hi, w, n, lab, p); line(p, f'{a} against {b} {M[:, i].mean():.4f} {M[:, j].mean():.4f} {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n} {lab}')
        return sum(len(v) for v in V)
    SAME = [(f'quantum {q}', f'classical {q}', f'A{q}') for q in (2, 3, 4)]; PAR = [(f'quantum {q}', f'classical {q + 1}', f'B{q}') for q in (2, 3, 4)]; ST = [('quantum 2', 'classical 4', 'D2'), ('quantum 3', 'classical 9', 'D3'), ('quantum 4', 'classical 16', 'D4')]
    assert group('original', ID, 'e6', 0, SAME + PAR + ST) == F['e6.windows'][0]; group('wide', ID[:6], 'e6w', 0, SAME); group('narrow', ID[:6], 'e6n', 0, SAME); group('original', ID[:7], 'e6m', 0, SAME + PAR, 'mean')
    for d, key in (('wide', 'e6w'), ('narrow', 'e6n')): v = [float(x) for x in re.search(rf'6B {d}.*?share of steps[^\[]*\[([^\]]*)\]', T, re.S)[1].split()]; [put(f'{key}.share.{s}', x, p) for s, x in zip(('fall', 'steady', 'rise', 'big'), v)]
    m = re.search(rf'best quantum\s+against chain\s+{num} {num}\s+{num} \[{num}, {num}\] quantum better (\d+)/{n}\s+(HELPS|HURTS|NO CLEAR DIFFERENCE)', T); put('e6.best', float(m[1]), p); put('e6.chain', float(m[2]), p); comp('e6.C', float(m[3]), float(m[4]), float(m[5]), int(m[6]), n, m[7], p)
    t = T.split('all 80 rivers together')[1]
    for a, b, k in SAME + PAR + ST: m = re.search(rf'{a}\s+against {b}\s+{num} {num}\s+{num} \[{num}, {num}\] quantum better (\d+)/80\s+(HELPS|HURTS|NO CLEAR DIFFERENCE)', t); put(f'e26.{k}.q', float(m[1]), p); put(f'e26.{k}.c', float(m[2]), p); comp(f'e26.{k}', float(m[3]), float(m[4]), float(m[5]), int(m[6]), 80, m[7], p)

# ---------------------------------------------------------------- design values: (value, file, words that must be in it)
def design():
    C = json.load(open(f'{HERE}/design.json', encoding='utf-8'))
    for k, (v, f, words) in C.items(): line(f, words); put('c.' + k, v, f'{f}: "{words}"')
    put('c.minusone', -1, 'sign change'); put('e2.neg2', -F['e2.c2'][0], 'sign change'); put('e6.neg4', -F['e6.c4'][0], 'sign change') if 'e6.c4' in F else None
    r_ = [-F[f'{e}.A{q}.d'][0] / F[f'{e}.c{q}'][0] for e in ('e2', 'e6') if e + '.c4' in F for q in (2, 3, 4)]; assert max(r_) == -F['e2.A2.d'][0] / F['e2.c2'][0] and min(r_) == -F[f'e6.A4.d'][0] / F['e6.c4'][0]      # range quoted in Sect. 5.2
    assert min(F[f'{k}.worse'][0] for k in ('e5.D2', 'e5.D3', 'e5.D4', 'e6.D2', 'e6.D3', 'e6.D4')) == F['e6.D2.worse'][0]
def pilot():
    p = 'pilot/down.txt'; T = text(f'{X}/{p}').split('train')[0]; V = {m[1] + m[2]: np.array(m[3].split(), float) for m in re.finditer(r'(?m)^(hqmm|hmm)(\d+) +(.*)$', T)}
    for q in (2, 3, 4): a, b = V[f'hqmm{q}'], V[f'hmm{q}']; assert len(a) == len(b) == 9 and abs(a[:8].mean() - a[8]) < 1e-4 and abs(b[:8].mean() - b[8]) < 1e-4; put(f'p.q{q}', a[8], p); put(f'p.c{q}', b[8], p); put(f'p.w{q}', int((a[:8] < b[:8]).sum()), p)
    put('p.n', 8, p)
# ---------------------------------------------------------------- published values: (value, source text, page, words that must be on that page)
def published():
    C = json.load(open(f'{HERE}/published.json', encoding='utf-8'))
    for k, (v, f, page, words) in C.items():
        if f.endswith('.txt') and os.path.isdir(SRC):
            P = open(f'{SRC}/{f}', encoding='latin-1').read().split('\f')
            for w in ([words] if isinstance(words, str) else words): assert sq(w) in sq(P[page - 1]), f'{k}: not on page {page} of {f}: {w}'
        put('l.' + k, v, f'{f}, page {page}')
    g = lambda k: F['l.' + k][0]
    put('l.qk.mse', (g('qk.rmseQ') / g('qk.rmseC')) ** 2, 'ratio of squared RMSE, Table I of arXiv:2412.08851'); put('l.qk.unexplained', (1 - g('qk.r2Q')) / (1 - g('qk.r2C')), 'ratio of 1 - R2, same table')
    put('l.qt.shareC', g('qt.missC') / (g('qt.missC') + g('qt.trueC')), 'missed / (missed + correct warnings), arXiv:2407.08617 page 3'); put('l.qt.shareQ', g('qt.missQ') / (g('qt.missQ') + g('qt.trueQ')), 'same'); put('l.qt.ratio', g('qt.mseQ') / g('qt.mseC'), 'ratio of the two squared errors')
def wording():
    """Statements made in words in Sects. 6 and 7 and the abstract."""
    g = lambda k: F[k][0]; T = ('noent', 'rbf', 'logit', 'trees'); L = lambda k: g(k + '.label')
    assert all(g('e1.100.q') > g(f'e1.100.{k}') for k in T) and g('e1.100.trend') > g('e1.100.q') and g('e1.100.shots') < .75 * g('e1.100.q')
    assert [L(f'e1.{s}') for s in (50, 100, 250, 1000)] == ['HURTS'] + ['NO CLEAR DIFFERENCE'] * 3
    assert g('e4.r2.noent') > g('e4.r2.q') and g('e4.pred.noent') < g('e4.pred.q') and L('e4.imp') == 'NO CLEAR DIFFERENCE' and L('e4.pred') == L('e4.r2') == 'HURTS'
    assert L('e3.a') == 'HURTS' and L('e3.b') == 'NO CLEAR DIFFERENCE' and g('e3.b.none.top.lo') > 0
    assert [L(f'e2.A{q}') for q in (2, 3, 4)] == ['HELPS'] * 3 and [L(f'e2.B{q}') for q in (2, 3, 4)] == ['HURTS', 'HURTS', 'NO CLEAR DIFFERENCE'] and L('e2.C') == 'HELPS'
    assert all(g(f'e5.N{q}.{s}.d') > 0 and L(f'e5.N{q}.{s}') == 'NO CLEAR DIFFERENCE' for q in (3, 4) for s in ('e003', 'good'))
    assert all(L(f'{k}.A{q}') == 'HELPS' for k in ('e6w', 'e6n') for q in (2, 3, 4)) and [L(f'e6.{c}{q}') for c in 'ABD' for q in (2, 3, 4)] == [L(f'e2.{c}{q}') for c in 'AB' for q in (2, 3, 4)] + [L(f'e5.D{q}') for q in (2, 3, 4)] and L('e6.C') == L('e2.C') and [L(f'e6m.A{q}') for q in (2, 3, 4)] == ['HELPS', 'HELPS', 'NO CLEAR DIFFERENCE']      # Sect. 5.2
    # further statements made in words
    assert g('p.w2') == g('p.w3') == 8 == g('p.n') and g('p.w4') == 5 and all(g(f'e2.noise.q{q}.{e}') < g(f'e2.noise.c{q}.{e}') for q in (2, 3, 4) for e in (1, 5, 10, 20))
    assert g('e1.1000.logit.w') == .75 * g('e1.1000.logit.n') - 1 and g('e1.1000.logit.lo') > 0 and g('e6n.A4.w') == .75 * g('e6n.A4.n')
    assert g('e4.imp.net') < g('e4.imp.q') < g('e4.imp.free') and all(g(f'e4.imp.{k}.lo') < 0 < g(f'e4.imp.{k}.hi') and 2 < g('e4.pred.q') / g(f'e4.pred.{k}') < 3.25 and g(f'e4.pred.{k}.worse') == 40 and g(f'e4.r2.{k}') < .2 for k in ('noent', 'net', 'free'))
    assert g('e3.a.xc3.w') == g('e3.a.xc4.w') and max(-g('e3.a.xc3.d'), -g('e3.a.xc4.d')) < g('e3.a.none.d') / 4 and g('e3.a.xc3.top.lo') > 0 and g('e3.a.xc4.top.lo') > 0 and abs(g('e3.b.flast.d')) < .001
    assert g('e5.D3.worse') == min(g(f'e5.D{q}.worse') for q in (2, 3, 4)) and abs(g('c.wait') / g('c.cohhi') / 2 - g('c.goodpw')) < .0005 and abs(g('c.wait') / g('c.cohlo') / 2 - g('c.poorpw')) < .0015
    assert g('e2.c5chain') < 0 and g('e6.c5') < g('e6.chain') and 1.4 < g('l.qt.shareQ') / g('l.qt.shareC') < 1.6 and g('l.qt.parQ') < g('l.qt.parC') / 2 and L('e5.R2.none.5') == 'NO CLEAR DIFFERENCE' and g('e5.R2.none.5.hi') < 0 and L('e5.N2.poor') == 'HURTS'
    if 'e6.A2.d' in F: assert [L(f'e6.A{q}') for q in (2, 3, 4)] == ['HELPS'] * 3 and all(L(f'e6.B{q}') != 'HELPS' for q in (2, 3, 4)) and all(L(f'e6.D{q}') == 'HURTS' for q in (2, 3, 4)), 'Sects. 6 and 7 must be rewritten: experiment 6 differs'
def load():
    if not F: [g() for g in (exp1, exp2, exp3, exp4, exp5, exp6, design, pilot, published, wording)]
    return F
if __name__ == '__main__':
    import time; t = time.time(); load(); P_ = 0 if os.path.isdir(SRC) else sum(k.startswith('l.') for k in F); print(len(F) - P_, 'numbers confirmed in', round(time.time() - t), 's'); print(P_, 'values from other papers taken from published.json, not checked here: the texts of those papers are not part of this folder') if P_ else None
    for k, (v, s) in F.items():
        if len(sys.argv) > 1 and re.search(sys.argv[1], k): print(f'{k:28s}{v!s:24.22s}{s}')
