"""Experiment 2 (RULES-2-3.md). python -B exp2.py hourly.npz outdir workers [steps, default 1500: see DEVLOG.md] [rivers,comma]"""
import os, sys, time, traceback
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
import numpy as np
from series import *
Q, K, NOISE, STARTS = (2, 3, 4), (2, 3, 4, 5), (.01, .05, .1, .2), 20
NAMES = [f'quantum {d}' for d in Q] + [f'classical {d}' for d in K]
def chain(sym, orders=5, a=4.):
    """counts of the next symbol after the last k symbols, k=0..5, each smoothed towards the shorter history"""
    P = [np.full(4, .25)]
    for k in range(orders + 1):
        N = np.zeros((4,) * (k + 1)); w = np.lib.stride_tricks.sliding_window_view(sym, k + 1); w = w[(w >= 0).all(1)]; np.add.at(N, tuple(w.T), 1)
        P.append((N + a * P[-1]) / (N.sum(-1, keepdims=True) + a))
    return P[1:]
def chain_bits(P, k, w): return -np.log2(P[k][tuple(w[:, WARM - k + j:L - k + j] for j in range(k + 1))]).mean(1)
def river(job):
    f, name, out, steps = job; t = time.time()
    try:
        import torch, psutil; torch.set_num_threads(1); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        from memory_models import fit, bits
        z = np.load(f); h, drop = clean(z[name]); t0 = int(z[name + '_t0']); y = z[name + '_years']; lev, s0 = three_hourly(h, t0); chg = np.diff(lev); s0 += 1
        a, b, c, e = [hour(v) // 3 for v in (y[0], y[1] + 1, y[2] + 1, y[3] + 1)]; tr = slice(max(a - s0, 0), b - s0); big = big_rise(chg[tr]); sym = symbols(chg, big)
        strain = sym[tr]; good = np.flatnonzero((np.lib.stride_tricks.sliding_window_view(strain, L) >= 0).all(1)); va, _ = calendar_windows(sym, s0, b, c); te, blk = calendar_windows(sym, s0, c, e); em, _ = calendar_windows(sym, s0, a, b)
        assert min(len(good), len(va), len(te), len(em)) >= 10, f'too few windows {len(good), len(va), len(te), len(em)}'
        T_ = lambda w: torch.from_numpy(np.ascontiguousarray(w)); va, te_, em = T_(va), T_(te), T_(em); best, mean, vals, noisy = [], [], [], []
        for i, nm in enumerate(NAMES):
            kind, d = nm.split(); d = int(d); rng = np.random.default_rng([20261223, i]); draw = lambda n: T_(strain[rng.choice(good, n)[:, None] + np.arange(L)])
            T, m = fit(kind, d, STARTS, 1000 + i, draw, steps=steps, em_x=em, val_x=va); v = bits(T, m, va).mean(1); s = bits(T, m, te_); j = int(v.argmin())
            best.append(s[j].numpy()); mean.append(s.mean(0).numpy()); vals.append(v.numpy()); noisy.append([bits(T[j:j + 1], m, te_, noise=q)[0].numpy() for q in NOISE])
        P = chain(strain); cv = [chain_bits(P, k, va.numpy()).mean() for k in range(1, 6)]; k = 1 + int(np.argmin(cv)); ch = chain_bits(P, k, te)
        r = dict(best=np.array(best).T, mean=np.array(mean).T, val=np.array(vals), noisy=np.array(noisy), chain=ch, chain_order=k, chain_val=cv, blocks=blk, big=big, dropped=drop, share=np.bincount(te[:, WARM:].ravel(), minlength=4) / te[:, WARM:].size, seconds=time.time() - t)
        assert all(np.isfinite(np.asarray(v, float)).all() for v in r.values()), 'non-finite result'
        np.savez(f'{out}/{name}.tmp.npz', **r); os.replace(f'{out}/{name}.tmp.npz', f'{out}/{name}.npz'); return name, None
    except Exception: return name, traceback.format_exc()
def report(out, names):
    R = [dict(np.load(f'{out}/{n}.npz')) for n in names]; n = len(R); qv = np.array([r['val'][:3].min(1) for r in R]); bq = [int(q.argmin()) for q in qv]
    V = [np.c_[r['best'], r['chain'], r['best'][:, q], r['mean'], r['noisy'].transpose(2, 0, 1).reshape(len(r['chain']), -1)] for r, q in zip(R, bq)]; M = np.array([v.mean(0) for v in V]); B = boot(V, [r['blocks'] for r in R])
    col = NAMES + ['chain', 'best quantum']; print(f'{n} rivers, test windows per river {min(len(v) for v in V)}-{max(len(v) for v in V)}, chain length chosen {np.bincount([r["chain_order"] for r in R], minlength=6)[1:]}, quantum size chosen {np.bincount(bq, minlength=3)}\n\nmean bits per step (lower is better); average over all 20 starts')
    for i, c in enumerate(col): print(f'{c:14s}{M[:, i].mean():.4f}' + (f'   {M[:, 9 + i].mean():.4f}' if i < 7 else ''))
    def pair(q, c, qc=None): i, j = col.index(q), col.index(c); d = M[:, i] - M[:, j]; lo, hi = np.quantile(B[:, i] - B[:, j], [.025, .975]); return d.mean(), lo, hi, int((d < 0).sum())
    for title, ps in (('2A same memory size', [(f'quantum {d}', f'classical {d}') for d in Q]), ('2B same number of parameters', [(f'quantum {d}', f'classical {d + 1}') for d in Q]), ('2C against simple history', [('best quantum', 'chain')])):
        print('\n' + title); al = []
        for p in ps: d, lo, hi, w = pair(*p); al.append((d, lo, hi, w)); print(f'  {p[0]:13s} minus {p[1]:12s}{d:+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n}  {label(1, [d], [lo], [hi], [w], n)}')
        if len(ps) > 1: print('  all three together:', label(1, *zip(*al), n))
    print('\nnoise per step, best start, not retrained: ' + ' '.join(f'{int(q * 100)}%' for q in NOISE)); o = 16
    for i, c in enumerate(NAMES): print(f'{c:14s}{M[:, i].mean():.4f} | ' + ' '.join(f'{M[:, o + 4 * i + j].mean():.4f}' for j in range(4)))
    print('\nby river: ' + ', '.join(col)); [print(f'{a:14s}' + ' '.join(f'{v:.3f}' for v in m[:9]) + f"  shares {np.round(r['share'], 2)} {float(r['seconds']):.0f}s") for a, m, r in zip(names, M, R)]
if __name__ == '__main__':
    from multiprocessing import Pool
    f, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1500; z = np.load(f); names = [k[:-3] for k in z.files if k.endswith('_t0')]
    if len(sys.argv) > 5: names = sys.argv[5].split(',')
    os.makedirs(out, exist_ok=True); t = time.time(); todo = [n for n in names if not os.path.exists(f'{out}/{n}.npz')]
    with Pool(nw) as p: bad = [r for r in p.imap_unordered(river, [(f, n, out, steps) for n in todo]) if r[1]]
    for n, e in bad: print('FAILED', n, e)
    if bad: sys.exit(1)
    report(out, names); print(f'\nall {len(names)} rivers finished, total {time.time() - t:.0f} s')
