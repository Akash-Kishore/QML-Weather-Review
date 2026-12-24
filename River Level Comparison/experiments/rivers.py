"""Hourly river levels for the eight development rivers -> features, 24 h targets and year splits.
Reads the December project files (read-only) and writes one file next to this script."""
import sys, json, numpy as np
SRC, OUT = sys.argv[1:3]
H = 3600 * 10**9
ts = lambda s: int(np.datetime64(s, 'h').astype(int))
series = {}
parts = [np.load(f'{SRC}/FD Tributaries/{f}.npz') for f in ('past', 'test')]
for sid, name in ((0, 'FortDodge'), (1, 'CedarRapids')):
    T = np.concatenate([p['t'][p['site'] == sid] // H for p in parts]); W = np.concatenate([p['h'][p['site'] == sid] for p in parts])
    t0 = T.min() - 72; a = np.full(T.max() - t0 + 1, np.nan)
    for j in range(73): a[T - 72 + j - t0] = W[:, j]
    series[name] = (t0, a)
    y = np.concatenate([p['y'][p['site'] == sid] for p in parts]); z = np.concatenate([p['z'][p['site'] == sid] for p in parts])
    print(name, 'flood level lies between', z[y == 0].max(), 'and', z[y == 1].min() if (y == 1).any() else None)
panel = json.load(open(f'{SRC}/FD External/panel.json'))
stage = {}
for k in ('ERKM7', 'KINN7', 'MRRM6', 'WTVO1', 'RMDV2', 'Chehalis'):
    series[k] = (ts('2021-01-01'), np.load(f'{SRC}/FD External/{k}.npz')['s'][::4]); stage[k] = panel[k]['threshold']
out = {}
for n, (t0, s) in series.items():
    N = len(s); lag = lambda k: np.r_[np.full(k, np.nan), s[:N - k]]
    past = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(72, np.nan), s], 73)
    fut = np.lib.stride_tricks.sliding_window_view(np.r_[s, np.full(24, np.nan)], 25)[:, 1:]
    X = np.c_[s, s - lag(3), s - lag(12), s - lag(24), past.max(1) - s, past.mean(1)]
    z = fut.max(1); t = t0 + np.arange(N); yr = t.astype('datetime64[h]').astype('datetime64[Y]').astype(int) + 1970
    ok = np.isfinite(X).all(1) & np.isfinite(z) & (t % 3 == 0)
    iowa = n in ('FortDodge', 'CedarRapids')
    sp = np.where(yr <= (2016 if iowa else 2022), 0, np.where(yr <= (2020 if iowa else 2023), 1, 2))
    X, z, sp, t, lev = X[ok], z[ok], sp[ok], t[ok], s[ok]
    high = np.quantile(lev[sp == 0], .95)
    for k, v in dict(X=X, z=z, split=sp, t=t, high=high).items(): out[f'{n}_{k}'] = v
    row = []
    for g in range(3):
        m = (sp == g) & (lev < high); p = m & (z >= high); ev = int((np.diff(t[p]) > 72).sum() + (p.sum() > 0))
        row.append(f'{int(m.sum())} rows/{int(p.sum())} positive/{ev} events')
    f = stage.get(n); of = '' if f is None else f' | official flood level {f}: positives below it ' + str([int(((sp == g) & (lev < f) & (z >= f)).sum()) for g in range(3)])
    print(n, 'high-water level', round(float(high), 2), '| train, validation, test:', ' ; '.join(row), of)
np.savez(OUT + '/rivers.npz', **out)
