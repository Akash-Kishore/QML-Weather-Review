"""Experiment 3 (RULES-2-3.md). python -B exp3.py hourly.npz outdir workers [repeats] [river:year,...]"""
import os, sys, time, traceback
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
import numpy as np
from series import *
HIST, AHEAD, BLOCK = 72, 24, 14 * 24
MEM = [('quantum', 3), ('classical', 3), ('classical', 4)]
VAR = ['no extra data', 'extra: quantum 3', 'extra: classical 3', 'extra: classical 4', 'extra: repeated real', 'correct: quantum 3', 'correct: classical 3', 'correct: classical 4', 'correct: last 8 changes']
def rows(h, i):
    """i: positions with full history and full next 24 hours. Features: level now, earlier levels minus now. Target: highest level ahead minus now."""
    now = h[i]; return np.c_[now, h[i[:, None] - np.arange(1, HIST + 1)] - now[:, None]].astype(np.float32), h[i[:, None] + np.arange(1, AHEAD + 1)].max(1) - now
def usable(h):
    bad = np.r_[0, np.cumsum(np.isnan(h))]; i = np.arange(HIST, len(h) - AHEAD); return i[bad[i + AHEAD + 1] == bad[i - HIST]]
def sampler():
    from numba import njit
    @njit(cache=True)
    def sample(T, b0, e, n, length, burn, seed):       # symbol sequences drawn from one memory
        np.random.seed(seed); _, D, _ = T.shape; X = T.shape[0]; out = np.empty((n, length), np.int64); a = np.empty((X, D)); p = np.empty(X)
        for r in range(n):
            b = b0.copy()
            for t in range(burn + length):
                s = 0.
                for k in range(X):
                    q = 0.
                    for j in range(D):
                        v = 0.
                        for i in range(D): v += b[i] * T[k, i, j]
                        a[k, j] = v; q += v * e[j]
                    p[k] = max(q, 0.); s += p[k]
                u = np.random.random() * s; k = 0
                while k < X - 1 and u >= p[k]: u -= p[k]; k += 1
                for j in range(D): b[j] = a[k, j] / p[k]
                if t >= burn: out[r, t - burn] = k
        return out
    return sample
def to_rows(seq, seg, seg_sym, levels, rng):
    """32 symbols -> 96 hourly levels using real 3-hour changes with the same symbol; the forecast is made after step 24"""
    pick = np.empty(seq.shape, int)
    for k in range(4): m = seq == k; pick[m] = rng.choice(np.flatnonzero(seg_sym == k), m.sum()) if m.any() else 0
    c = np.cumsum(seg[pick].reshape(len(seq), -1), 1); H = np.c_[np.zeros(len(seq)), c]; H = H - H[:, [HIST]] + rng.choice(levels, len(seq))[:, None]
    now = H[:, HIST]; return np.c_[now, H[:, HIST - 1::-1] - now[:, None]].astype(np.float32), H[:, HIST + 1:HIST + AHEAD + 1].max(1) - now
def job(a):
    f, name, year, out, reps = a; t = time.time(); tag = f'{name}_{year}'
    try:
        import torch, psutil; torch.set_num_threads(1); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        from memory_models import fit, follow
        sample = sampler(); z = np.load(f); h, _ = clean(z[name]); t0 = int(z[name + '_t0']); A, M, Y, E = [hour(v) - t0 for v in (year - 3, year - 1, year, year + 1)]; A = max(A, 0)
        ok = usable(h); train = ok[(ok >= A + HIST) & (ok + AHEAD < Y) & ((ok + t0) % 3 == 0)]; test = ok[(ok >= Y) & (ok < E)]; early, last = train[train + AHEAD < M], train[train >= M]
        assert min(len(early), len(last), len(test)) > 500, f'too few rows {len(early), len(last), len(test)}'
        Xtr, ytr = rows(h, train); Xte, yte = rows(h, test); Xe, ye = rows(h, early); Xl, yl = rows(h, last)
        # 3-hour symbols at the three possible starting hours; only the first is used for fitting
        P = []
        for p in range(3): lev, s0 = three_hourly(h, t0, p); P.append((np.diff(lev), (s0 + 1) * 3 + p - t0))     # change ending at hour position start + 3 * step
        chg, first = P[0]; pos = first + 3 * np.arange(len(chg)); intrain = (pos - 3 >= A) & (pos < Y); big = big_rise(chg[intrain]); S = [(symbols(c, big), s) for c, s in P]
        sy = S[0][0]; strain = sy[intrain]; good = np.flatnonzero((np.lib.stride_tricks.sliding_window_view(strain, L) >= 0).all(1)); T_ = lambda w: torch.from_numpy(np.ascontiguousarray(w)); em = T_(strain[good[::SCORED][:, None] + np.arange(L)])
        segpos = pos[intrain & (sy >= 0)]; seg = np.stack([h[segpos - 2] - h[segpos - 3], h[segpos - 1] - h[segpos - 2], h[segpos] - h[segpos - 1]], 1); fin = np.isfinite(seg).all(1); seg, segsym = seg[fin], sy[intrain & (sy >= 0)][fin]
        steps_of = lambda i: ((i[:, None] - first) // 3 - np.arange(HIST // 3 - 1, -(AHEAD // 3) - 1, -1)); hasbig = (sy[np.clip(steps_of(train), 0, len(sy) - 1)] == 3).any(1); realbig = np.flatnonzero(hasbig); extra = len(train) // 2
        assert len(realbig) > 20, 'too few real big-rise windows'
        def states(T, m, i):                         # memory state at each hour position i, from the record that ends exactly at that hour
            st = np.empty((len(i), T.shape[-1]), np.float32)
            for p in range(3): s, s1 = S[p]; w = (i - s1) % 3 == 0; F = follow(T[None].contiguous().numpy(), m.b0.numpy(), m.e.numpy().copy(), s)[0]; st[w] = F[(i[w] - s1) // 3]
            return st
        mem = []
        for i, (kind, d) in enumerate(MEM):
            rng = np.random.default_rng([20261223, year, i]); draw = lambda n: T_(strain[rng.choice(good, n)[:, None] + np.arange(L)]); mem.append(fit(kind, d, reps, 2000 + i, draw, em_x=em, val_x=em))
        tm = time.time() - t; big_model = lambda s: HGB(loss='absolute_error', max_iter=100, max_bins=127, max_features=.5, early_stopping=False, random_state=s); small = lambda s: HGB(loss='absolute_error', max_iter=50, max_leaf_nodes=8, max_features=.5, early_stopping=False, random_state=s)
        def changes(i): return (h[i[:, None] - 3 * np.arange(8)] - h[i[:, None] - 3 * np.arange(1, 9)]).astype(np.float32)
        out_p = np.empty((len(VAR), reps, len(test)), np.float32); kept = np.zeros((3, reps))
        for r in range(reps):
            rng = np.random.default_rng([7, year, r]); base = big_model(r).fit(Xtr, ytr).predict(Xte); out_p[0, r] = base
            for i, (T, m) in enumerate(mem):
                got, n, tried = [], 0, 0
                while n < extra: q = sample(T[r].contiguous().numpy(), m.b0.numpy(), m.e.numpy().copy(), 8000, (HIST + AHEAD) // 3, 24, 1000 * r + 10 * i + len(got)); tried += len(q); q = q[(q == 3).any(1)]; got.append(q); n += len(q); assert tried < 4e6, 'generator hardly ever makes a big rise'
                kept[i, r] = n / tried; Xg, yg = to_rows(np.concatenate(got)[:extra], seg, segsym, h[train], rng); out_p[1 + i, r] = big_model(r).fit(np.r_[Xtr, Xg], np.r_[ytr, yg]).predict(Xte)
            k = rng.choice(realbig, extra); out_p[4, r] = big_model(r).fit(np.r_[Xtr, Xtr[k]], np.r_[ytr, ytr[k]]).predict(Xte)
            f0 = big_model(r).fit(Xe, ye).predict(Xl); res = yl - f0
            for i in range(4):
                g = (lambda q: states(mem[i][0][r], mem[i][1], q)) if i < 3 else changes; out_p[5 + i, r] = base + small(r).fit(np.c_[f0, g(last)], res).predict(np.c_[base, g(test)])
        assert np.isfinite(out_p).all() and np.isfinite(yte).all(), 'non-finite forecast'
        err = np.abs(out_p - yte).mean(1); top = yte >= np.quantile(yte, .95); blk = (test + t0) // BLOCK; ub, ix = np.unique(blk, return_inverse=True); agg = lambda v: np.array([np.bincount(ix, q, len(ub)) for q in np.atleast_2d(v)]).T
        r = dict(err=agg(err), err_top=agg(err * top), zero=agg(np.abs(yte))[:, 0], zero_top=agg(np.abs(yte) * top)[:, 0], n=np.bincount(ix, minlength=len(ub)), blocks=ub, spread=out_p.std(1).mean(1), rep_err=np.abs(out_p - yte).mean(2), realbig=hasbig.mean(), genbig=kept.mean(1), seconds=time.time() - t, mem_seconds=tm)
        np.savez(f'{out}/{tag}.tmp.npz', **r); os.replace(f'{out}/{tag}.tmp.npz', f'{out}/{tag}.npz'); return tag, None
    except Exception: return tag, traceback.format_exc()
def report(out, jobs):
    names = list(dict.fromkeys(n for n, _ in jobs)); D = {(n, y): dict(np.load(f'{out}/{n}_{y}.npz')) for n, y in jobs}; J = {n: [D[n, y] for m, y in jobs if m == n] for n in names}; n = len(names)
    cat = lambda k: [np.concatenate([d[k] for d in J[m]]) for m in names]; E, Z, ET, ZT, B = [cat(k) for k in ('err', 'zero', 'err_top', 'zero_top', 'blocks')]
    share = np.array([e.sum(0) / z.sum() for e, z in zip(E, Z)]); top = np.array([e.sum(0) / z.sum() for e, z in zip(ET, ZT)])
    rng = np.random.default_rng(0); u = np.unique(np.concatenate(B)); bt = np.empty((2000, len(VAR))); bz = np.empty_like(bt); full = lambda V, w: np.array([[np.bincount(np.searchsorted(u, b), q, len(u)) for q in np.atleast_2d(v.T)] for v, b in zip(V, B)])
    FE, FZ, FT, FZT = full(E, 0), full(Z, 0), full(ET, 0), full(ZT, 0)
    for i in range(2000): w = rng.multinomial(len(u), np.full(len(u), 1 / len(u))); r = rng.integers(n, size=n); bt[i] = np.mean((FE[r] @ w) / (FZ[r] @ w), 0); bz[i] = np.nanmean((FT[r] @ w) / np.where(FZT[r] @ w > 0, FZT[r] @ w, np.nan), 0)
    yr = {m: np.array([d['err'].sum(0) / d['zero'].sum() for d in J[m]]) for m in names}; change = np.array([np.abs(np.diff(yr[m], axis=0)).mean(0) if len(yr[m]) > 1 else np.full(len(VAR), np.nan) for m in names]); spread = np.array([np.mean([d['spread'] / (d['zero'].sum() / d['n'].sum()) for d in J[m]], 0) for m in names])
    print(f"{n} rivers, {len(jobs)} river-years; big-rise windows: real {np.mean([d['realbig'] for d in D.values()]):.3f}, generated q3/c3/c4 {np.round(np.mean([d['genbig'] for d in D.values()], 0), 3)}")
    print(f"\n{'error as a share of the no-change error':42s}  all hours | largest 5% of rises | year-to-year change | spread between repeats")
    for i, v in enumerate(VAR): print(f'{v:42s}{share[:, i].mean():11.4f} | {top[:, i].mean():.4f} | {np.nanmean(change[:, i]):.4f} | {spread[:, i].mean():.4f}')
    for title, q, cs in (('3a quantum-generated extra data', 1, (0, 2, 3, 4)), ('3b quantum-memory correction', 5, (0, 6, 7, 8))):
        print('\n' + title); al = []
        for c in cs: d = share[:, q] - share[:, c]; lo, hi = np.quantile(bt[:, q] - bt[:, c], [.025, .975]); al.append((d.mean(), lo, hi, int((d < 0).sum()))); dt = (top[:, q] - top[:, c]).mean(); lt, ht = np.nanquantile(bz[:, q] - bz[:, c], [.025, .975]); print(f'  minus {VAR[c]:25s}{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] better on {al[-1][3]}/{n}   | large rises {dt:+.4f} [{lt:+.4f}, {ht:+.4f}]')
        print('  label:', label(1, *zip(*al), n))
    print('\nby river (all hours)'); [print(f'{m:14s}' + ' '.join(f'{v:.3f}' for v in s)) for m, s in zip(names, share)]
if __name__ == '__main__':
    from multiprocessing import Pool
    f, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]); reps = int(sys.argv[4]) if len(sys.argv) > 4 else 20; z = np.load(f); jobs = [(k[:-3], y) for k in z.files if k.endswith('_t0') for y in range(max(int(z[k[:-3] + '_years'][0]) + 3, 2021), int(z[k[:-3] + '_years'][3]) + 1)]
    if len(sys.argv) > 5: jobs = [(j.split(':')[0], int(j.split(':')[1])) for j in sys.argv[5].split(',')]
    os.makedirs(out, exist_ok=True); t = time.time(); todo = [j for j in jobs if not os.path.exists(f'{out}/{j[0]}_{j[1]}.npz')]
    with Pool(nw) as p: bad = [r for r in p.imap_unordered(job, [(f, n, y, out, reps) for n, y in todo]) if r[1]]
    for n, e in bad: print('FAILED', n, e)
    if bad: sys.exit(1)
    report(out, jobs); D = [np.load(f'{out}/{n}_{y}.npz') for n, y in jobs]; print(f"\nall {len(jobs)} river-years finished, seconds each {np.mean([d['seconds'] for d in D]):.0f} (memory fits {np.mean([d['mem_seconds'] for d in D]):.0f}), total {time.time() - t:.0f} s")
