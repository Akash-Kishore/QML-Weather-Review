"""Checks for experiment 3. python -B check_exp3.py tmpdir"""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import numpy as np, exp3; from series import *
out=sys.argv[1]; os.makedirs(out,exist_ok=True); z=dict(np.load('dev_hourly.npz')); n='WTVO1'
# 1 rows built from symbols: one known 3-hour segment per symbol, compared with a hand-built record
rng=np.random.default_rng(1); seg=rng.normal(size=(4,3)); q=rng.integers(4,size=(5,32)); X,y=exp3.to_rows(q,seg,np.arange(4),np.array([7.]),rng)
for r in range(5):
    h=np.r_[0,np.cumsum(seg[q[r]].ravel())]; h=h-h[72]+7; A,b=exp3.rows(h,np.array([72])); assert np.allclose(A[0],X[r],atol=1e-5) and np.isclose(b[0],y[r])
print('generated rows match rows built from the same hourly record')
# 2 no look-ahead: change every level after 1 July of the test year
cut=int(np.datetime64('2024-07-01T00','h').astype(int)); w=dict(z); h=z[n].copy(); i=cut-int(z[n+'_t0']); h[i:]=h[i:]*1.7+3; w[n]=h
for tag,d in(('a',z),('b',w)):
    os.makedirs(f'{out}/{tag}',exist_ok=True); np.savez(f'{out}/{tag}.npz',**d); r=exp3.job((f'{out}/{tag}.npz',n,2024,f'{out}/{tag}',1)); assert r[1] is None,r[1]
a,b=[np.load(f'{out}/{t}/{n}_2024.npz') for t in 'ab']; m=(a['blocks']+1)*exp3.BLOCK+24<cut; m2=(b['blocks']+1)*exp3.BLOCK+24<cut
print('blocks before the change',m.sum(),'largest difference in error',np.abs(a['err'][m]-b['err'][m2]).max(),'| after the change',np.abs(a['err'][~m][:5].sum(0)-b['err'][~m2][:5].sum(0)).max())
assert np.array_equal(a['err'][m],b['err'][m2]); print('forecasts before the change are identical: no look-ahead')
