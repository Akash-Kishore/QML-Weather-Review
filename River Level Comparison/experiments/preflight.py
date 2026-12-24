"""Data-only check that every river can run in experiments 2 and 3. Prints counts, never a score. python -B preflight.py hourly.npz"""
import sys, numpy as np
from series import *; from exp3 import usable, rows, HIST, AHEAD
z=np.load(sys.argv[1]); bad=0; C=[]
for n in [k[:-3] for k in z.files if k.endswith('_t0')]:
    h,drop=clean(z[n]); t0=int(z[n+'_t0']); lev,s0=three_hourly(h,t0); chg=np.diff(lev); s0+=1; a,b,c,e=[hour(v)//3 for v in (2012,2019,2021,2025)]; big=big_rise(chg[max(a-s0,0):b-s0]); sym=symbols(chg,big)
    tr=len(calendar_windows(sym,s0,a,b)[0]); va=len(calendar_windows(sym,s0,b,c)[0]); te=len(calendar_windows(sym,s0,c,e)[0]); share=np.bincount(sym[max(a-s0,0):b-s0]+1,minlength=5)[1:]; share=share/share.sum(); r=[]
    for y in range(2021,2025):
        A,M,Y,E=[hour(v)-t0 for v in (y-3,y-1,y,y+1)]; ok=usable(h); T=ok[(ok>=A+HIST)&(ok+AHEAD<Y)&((ok+t0)%3==0)]; S=ok[(ok>=Y)&(ok<E)]; g=chg[(np.arange(len(chg))+s0)*3>=hour(y-3)]; g=g[:(3*8766)//3]; br=big_rise(g); H=rows(h,T)[1]; r.append((int((T+AHEAD<M).sum()),int((T>=M).sum()),len(S),int((H>br).sum())))
    r=np.array(r); good=min(tr,va,te)>=10 and (r[:,:3]>500).all() and (r[:,3]>20).all() and (share>.001).all(); bad+=not good
    C.append((tr,va,te)); print(f"{n:10s} windows {tr}/{va}/{te}  symbol shares {np.round(share,3)}  big rise > {big:.2f} ft  fewest rows early/last/test {r[:,:3].min(0)}  spikes dropped {drop}",'' if good else '  <-- PROBLEM')
C=np.array(C); print('rivers',len(C),'problems',bad,'| test windows total',C[:,2].sum(),'range',C[:,2].min(),C[:,2].max()); sys.exit(bad>0)
