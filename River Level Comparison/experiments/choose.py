"""Choose the new rivers by RULES-2-3.md and save their hourly levels in feet. python -I -B choose.py Hourly2.zip outdir workers
Reads each gauge file straight from the archive; nothing is unpacked to disk."""
import sys, os, io, zipfile, re, json, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); H0, H1, H2 = [int(np.datetime64(f'{y}-01-01T00', 'h').astype(int)) for y in (2012, 2021, 2025)]
UNIT = {'m': 1 / .3048, 'meter': 1 / .3048, 'meters': 1 / .3048, 'metre': 1 / .3048, 'ft': 1., 'feet': 1., 'foot': 1.}
def txt(v): return v.decode() if isinstance(v, bytes) else str(v)
def read(zf, name, level):
    """hourly level in feet from 2012 to 2024, on a complete hourly grid"""
    import h5py
    with h5py.File(io.BytesIO(zf.read(name)), 'r') as f:
        if level not in f: return None, 'no water level'
        v = f[level]; x = v[...].astype(float).ravel(); [x.__setitem__(x == float(np.ravel(v.attrs[a])[0]), np.nan) for a in ('_FillValue', 'missing_value') if a in v.attrs]; x[(x < -900)] = np.nan
        unit = txt(v.attrs['units']).strip().lower() if 'units' in v.attrs else None; tv = f['DateTime'] if 'DateTime' in f else f['time']; tu = txt(tv.attrs['units']); m = re.match(r'(second|minute|hour|day)s? since (\S+)[ T]?(\S*)', tu); assert m, tu
        raw = tv[...].astype(float) * {'second': 1, 'minute': 60, 'hour': 3600, 'day': 86400}[m[1]]; base = np.datetime64(m[2] + 'T' + (m[3] or '00:00:00')[:8], 's').astype(int); sec = np.round(raw + base).astype(np.int64)
    hr = sec // 3600; assert (sec % 3600 == 0).mean() > .99, 'times are not on the hour'
    ok = (hr >= H0) & (hr < H2); out = np.full(H2 - H0, np.nan); assert len(np.unique(hr[ok])) == ok.sum(), 'repeated hours'; out[hr[ok] - H0] = x[ok]; return out, unit
def check(a):
    path, name, level, factor = a; gid = re.search(r'(\d{8,15})', os.path.basename(name))[1]
    try:
        with zipfile.ZipFile(path) as z: h, unit = read(z, name, level)
        if h is None: return gid, dict(why=unit)
        h = h * factor; p1, p2 = np.isfinite(h[:H1 - H0]).mean(), np.isfinite(h[H1 - H0:]).mean(); c = np.diff(h[(-H0) % 3::3]); f = c[np.isfinite(c)]
        r = dict(p1=float(p1), p2=float(p2), unit=unit)
        if len(f) > 1000:
            r['moves'] = float((np.abs(f) > .02).mean()); q = np.clip(c, *np.quantile(f, [.001, .999]))
            for k in (4, 8): m = np.isfinite(c[k:]) & np.isfinite(c[:-k]); r[f'corr{3 * k}'] = float(np.corrcoef(q[k:][m], q[:-k][m])[0, 1]) if m.sum() > 1000 and q[k:][m].std() > 0 and q[:-k][m].std() > 0 else 1.
        return gid, r
    except Exception as e: return gid, dict(error=f'{type(e).__name__}: {e}')
if __name__ == '__main__':
    path, out, nw, level, factor = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5]); t = time.time(); os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(path) as z: names = {re.search(r'(\d{8,15})', os.path.basename(n))[1]: n for n in z.namelist() if n.endswith('.nc')}
    with Pool(nw) as p: R = dict(p.imap_unordered(check, [(path, n, level, factor) for n in names.values()], chunksize=16))
    json.dump(R, open(f'{out}/scan.json', 'w')); bad = {k: v['error'] for k, v in R.items() if 'error' in v}; print(len(names), 'gauge files read;', len(bad), 'could not be read', list(bad.items())[:5]); print('units', {u: sum(v.get('unit') == u for v in R.values()) for u in {v.get('unit') for v in R.values()}})
    ex = set(open(HERE + '/excluded_gauges.txt').read().split())
    def eligible(lim):
        S = [('has a level record', lambda k, v: 'p1' in v), ('not used before', lambda k, v: k not in ex), (f'{lim:.0%} of hours present in both periods', lambda k, v: v['p1'] >= lim and v['p2'] >= lim), ('level moves', lambda k, v: v.get('moves', 0) >= .05), ('not tidal or on a daily cycle', lambda k, v: max(v['corr12'], v['corr24']) < .5)]; k = sorted(R)
        for s, f in S: k = [g for g in k if f(g, R[g])]; print(f'  {s}: {len(k)} left')
        return k
    E = eligible(.85)
    if len(E) < 30: print('fewer than 30: limit lowered once to 75%'); E = eligible(.75)
    np.random.default_rng(20261223).shuffle(E); pick, n = [], {}
    for g in E:
        if n.get(g[:2], 0) < 4 and len(pick) < 40: pick.append(g); n[g[:2]] = n.get(g[:2], 0) + 1
    o = {}
    with zipfile.ZipFile(path) as z:
        for g in pick: h, _ = read(z, names[g], level); o[g] = h * factor; o[g + '_t0'] = H0; o[g + '_years'] = [2012, 2018, 2020, 2024]
    np.savez(f'{out}/new_hourly.npz', **o); print(len(pick), 'rivers chosen', pick, '\nby prefix', dict(sorted(n.items()))); print(f'{time.time() - t:.0f} s'); sys.exit(1 if len(pick) < 30 else 0)
