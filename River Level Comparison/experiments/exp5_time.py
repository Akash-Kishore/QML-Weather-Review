"""Experiment 5E: run time on this computer, one thread. python -B exp5_time.py forecast fitdir | python -B exp5_time.py train hourly.npz RIVER"""
import os,sys,time; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1'); import numpy as np
if sys.argv[1]=='forecast':
    import glob; from exp5_core import exact; from exp5 import ID; F=sys.argv[2]; R=sorted({os.path.basename(f)[:-6] for f in glob.glob(f'{F}/*_0.npz')})[:5]
    for k,i in ID.items():
        t=[]
        for n in R:
            z=np.load(f'{F}/{n}_{i}.npz'); a=(z['T'],z['b0'],z['e'],z['te'].astype(np.int64)); exact(*a)
            for _ in range(200): s=time.perf_counter(); exact(*a); t.append((time.perf_counter()-s)/z['te'].size*1e9)
        D=len(z['b0']); print(f'{k:14s} stored numbers {D-1:3d}, multiplications per step {D*D+D:4d}, {np.median(t):7.1f} nanoseconds per step (middle half {np.percentile(t,25):.1f}-{np.percentile(t,75):.1f})')
else:
    import torch; from series import *; from memory_models import fit; torch.set_num_threads(1); z=np.load(sys.argv[2]); n=sys.argv[3]; h,_=clean(z[n]); y=z[n+'_years']; lev,s0=three_hourly(h,int(z[n+'_t0'])); chg=np.diff(lev); s0+=1; a,b,c=[hour(v)//3 for v in(y[0],y[1]+1,y[2]+1)]; tr=slice(max(a-s0,0),b-s0); sym=symbols(chg,big_rise(chg[tr])); st=sym[tr]; good=np.flatnonzero((np.lib.stride_tricks.sliding_window_view(st,L)>=0).all(1)); T_=lambda w:torch.from_numpy(np.ascontiguousarray(w)); va,em=T_(calendar_windows(sym,s0,b,c)[0]),T_(calendar_windows(sym,s0,a,b)[0])
    for warm in(1,0):
        for kind,d in(('quantum',2),('classical',2),('quantum',3),('classical',3),('quantum',4),('classical',4)):
            g=np.random.default_rng(0); s=time.perf_counter(); fit(kind,d,20,0,lambda n_:T_(st[g.choice(good,n_)[:,None]+np.arange(L)]),steps=5 if warm else 1500,em_x=em,val_x=va,em_steps=10 if warm else 80); 
            if not warm: print(f'{kind} {d}: {time.perf_counter()-s:.0f} s to train 20 starts',flush=True)
