"""Refit the 2-state quantum memory of one river and save its operators. python -B verify_exp2_fit.py RIVER out.npz"""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'); import numpy as np, torch
from memory_models import *; from series import *; from exp2 import STARTS
torch.set_num_threads(1); n=sys.argv[1]; z=np.load('new-rivers/new_hourly.npz'); h,_=clean(z[n]); lev,s0=three_hourly(h,int(z[n+'_t0'])); chg=np.diff(lev); s0+=1; a,b,c,e=[hour(y)//3 for y in (2012,2019,2021,2025)]; tr=slice(max(a-s0,0),b-s0)
sym=symbols(chg,big_rise(chg[tr])); st=sym[tr]; good=np.flatnonzero((np.lib.stride_tricks.sliding_window_view(st,L)>=0).all(1)); va=calendar_windows(sym,s0,b,c)[0]; te=calendar_windows(sym,s0,c,e)[0]
g=np.random.default_rng([20261223,0]); m=Memory('quantum',2,STARTS,1000); opt=torch.optim.Adam([m.P],lr=.03); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1500,eta_min=.0015)
for _ in range(1500):
    x=torch.from_numpy(st[g.choice(good,64)[:,None]+np.arange(L)]); T=m.T(); dT=fast(T.detach(),m,x,W_SCORE)[1]; opt.zero_grad(); (T*dT/(64*72)).sum().backward(); opt.step(); sch.step()
K=torch.linalg.qr(torch.view_as_complex(m.P.detach()))[0].reshape(STARTS,4,2,2).numpy(); np.savez(sys.argv[2],K=K,va=va,te=te); print('fitted and saved')
