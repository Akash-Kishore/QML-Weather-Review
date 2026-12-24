"""Shared preparation: hourly level (ft) -> cleaned record, 3-hour symbols, calendar windows. No model code here."""
import numpy as np
STEADY, L, WARM = .02, 96, 24; SCORED = L - WARM
def clean(h):
    h = h.astype(float).copy(); d = np.diff(h); drop = 0
    for t in np.flatnonzero(np.abs(d) > 10):                 # one-hour jump above 10 ft that reverses within 3 hours -> missing
        for k in range(2, 5):
            if t + k < len(h) and np.isfinite(h[t]) and abs(h[t + k] - h[t]) < abs(d[t]) / 2: h[t + 1:t + k] = np.nan; drop += k - 1; break
    bad = np.isnan(h); e = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0])).reshape(-1, 2)
    for a, b in e:                                           # gaps of up to 3 hours are filled in a straight line
        if b - a <= 3 and a > 0 and b < len(h): h[a:b] = np.interp(np.arange(a, b), [a - 1, b], [h[a - 1], h[b]])
    return h, drop
def hour(year): return int(np.datetime64(f'{year}-01-01T00', 'h').astype(int))
def three_hourly(h, t0, phase=0):
    """level at hours with (hour % 3 == phase); returns levels and the 3-hour step number of the first one"""
    a = (phase - t0) % 3; return h[a::3], (t0 + a - phase) // 3
def big_rise(chg): return float(np.quantile(chg[chg > STEADY], .75))
def symbols(chg, big):
    s = np.full(len(chg), -1); ok = np.isfinite(chg); c = chg[ok]; s[ok] = np.where(c < -STEADY, 0, np.where(c <= STEADY, 1, np.where(c <= big, 2, 3))); return s
def calendar_windows(sym, s0, lo, hi):
    """windows of L steps whose scored part is one fixed 9-day calendar block inside steps lo..hi; only windows without gaps"""
    k = np.arange(-(-lo // SCORED), hi // SCORED); a = k * SCORED - WARM - s0; ok = (a >= 0) & (a + L <= len(sym)); k, a = k[ok], a[ok]
    w = sym[a[:, None] + np.arange(L)]; g = (w >= 0).all(1); return w[g], k[g]
def boot(V, blocks, n=2000, seed=0):
    """V: list (one per river) of blocks x models; blocks: calendar number of each row. Rivers and shared calendar blocks are resampled together."""
    rng = np.random.default_rng(seed); u = np.unique(np.concatenate(blocks)); R = len(V); S = np.zeros((R, len(u), V[0].shape[1])); P = np.zeros((R, len(u)))
    for r, (v, b) in enumerate(zip(V, blocks)): i = np.searchsorted(u, b); S[r, i] = v; P[r, i] = 1
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), n).astype(float); N = W @ P.T
    M = np.einsum('nb,rbm->nrm', W, S) / np.where(N > 0, N, np.nan)[..., None]; return np.stack([np.nanmean(M[i, rng.integers(R, size=R)], 0) for i in range(n)])
def label(win, diffs, los, his, rivers, n):
    """diffs = quantum minus control, lower is better"""
    if all(h < 0 for h in his) and all(r >= .75 * n for r in rivers): return 'HELPS'
    if any(l > 0 and n - r >= .75 * n for l, r in zip(los, rivers)): return 'HURTS'
    return 'NO CLEAR DIFFERENCE'
