"""Check of the archive's units and time stamps against a separate record. python -I -B verify_units_time.py Hourly2.zip
Two gauges of our earlier work (USGS levels in feet, UTC) are also in the archive. If units and times agree, changes in feet are 3.2808 times the archive's changes at zero time shift."""
import sys, os, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, choose
z = np.load(H + '/rivers.npz')
with zipfile.ZipFile(sys.argv[1]) as f:
    for k, g in (('FortDodge', '05480500'), ('CedarRapids', '05464500')):
        t, x = z[k + '_t'], z[k + '_X'][:, 0]; h, u = choose.read(f, f'Hourly2/{g}_hourly.nc', 'water_level'); R = {}
        for lag in range(-12, 13):
            i = t - choose.H0 + lag; ok = (i >= 0) & (i < len(h)); a, b, q = h[i[ok]], x[ok], t[ok]; m = np.isfinite(a) & np.isfinite(b); a, b, q = a[m], b[m], q[m]; c = np.diff(q) == 3; da, db = np.diff(a)[c], np.diff(b)[c]; R[lag] = (np.corrcoef(da, db)[0, 1], np.polyfit(da, db, 1)[0], np.median(b - 3.280839895 * a), len(a))
        best = max(R, key=lambda l: R[l][0]); r = R[best]; print(f'{g}: archive unit {u}; best time shift {best} h; correlation of 3-hour changes {r[0]:.5f}; feet per archive unit {r[1]:.4f}; constant offset {r[2]:+.2f} ft; {r[3]} hours compared'); assert best == 0 and r[0] > .999 and abs(r[1] - 3.2808) < .01
print('units and time stamps agree')
