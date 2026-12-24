"""Experiment 5, step 1: rebuild the models chosen in experiment 2 and train the 9- and 16-state classical memories.
python -B exp5_fit.py hourly.npz exp2dir|none outdir workers [rivers|all] [steps] [starts for new fits]"""
import os,sys,time,traceback; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import numpy as np
from series import *
NAMES=['quantum 2','quantum 3','quantum 4','classical 2','classical 3','classical 4','classical 5','classical 9','classical 16']
def job(a):
    f,name,old,out,i,steps,starts=a; tag=f'{name}_{i}'; t=time.time()
    try:
        import torch,psutil,memory_models as mm; torch.set_num_threads(1); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); Full=mm.Memory if not hasattr(mm,'Full') else mm.Full; mm.Full=Full
        z=np.load(f); h,_=clean(z[name]); t0=int(z[name+'_t0']); y=z[name+'_years']; lev,s0=three_hourly(h,t0); chg=np.diff(lev); s0+=1; A,b,c,e=[hour(v)//3 for v in(y[0],y[1]+1,y[2]+1,y[3]+1)]; tr=slice(max(A-s0,0),b-s0); sym=symbols(chg,big_rise(chg[tr])); st=sym[tr]
        good=np.flatnonzero((np.lib.stride_tricks.sliding_window_view(st,L)>=0).all(1)); va,_=calendar_windows(sym,s0,b,c); te,blk=calendar_windows(sym,s0,c,e); em,_=calendar_windows(sym,s0,A,b); T_=lambda w:torch.from_numpy(np.ascontiguousarray(w)); kind,d=NAMES[i].split(); d=int(d)
        saved=np.load(f'{old}/{name}.npz') if old!='none' and i<7 else None; j=int(saved['val'][i].argmin()) if saved is not None else None
        def make(kind,d,n,seed):                       # one start trains exactly as it did among the 20, because starts do not influence each other
            m=Full(kind,d,n,seed)
            if j is not None: m.P=m.P.detach()[j:j+1].clone().requires_grad_(); m.M=1
            made.append(m); return m
        made=[]; mm.Memory=make; g=np.random.default_rng([20261223,i]); draw=lambda n:T_(st[g.choice(good,n)[:,None]+np.arange(L)]); T,m=mm.fit(kind,d,20 if saved is not None else starts,1000+i,draw,steps=steps,em_x=T_(em),val_x=T_(va)); sec=time.time()-t
        v=mm.bits(T,m,T_(va)).mean(1); s=mm.bits(T,m,T_(te)); k=int(v.argmin()); gap=float(np.abs(s[k].numpy()-saved['best'][:,i]).max()) if saved is not None else np.nan; r=dict(T=T[k].numpy(),b0=m.b0.numpy(),e=m.e.numpy(),test=s[k].numpy(),mean=s.mean(0).numpy(),val=v.numpy(),gap=gap,seconds=sec,va=va,te=te,blocks=blk,share=np.bincount(st[st>=0],minlength=4)/(st>=0).sum(),change=np.array([big_rise(chg[tr])]))
        if kind=='quantum': r['K']=torch.linalg.qr(torch.view_as_complex(m.P.detach()))[0].reshape(-1,4,d,d)[k].numpy()
        assert saved is None or gap<1e-6,f'rebuilt model does not match experiment 2: {gap}'; np.savez(f'{out}/{tag}.tmp.npz',**r); os.replace(f'{out}/{tag}.tmp.npz',f'{out}/{tag}.npz'); return tag,None
    except Exception: return tag,traceback.format_exc()
if __name__=='__main__':
    from multiprocessing import Pool
    f,old,out,w=sys.argv[1:5]; z=np.load(f); R=[k[:-3] for k in z.files if k.endswith('_t0')]; R=R if len(sys.argv)<6 or sys.argv[5]=='all' else sys.argv[5].split(','); steps=int(sys.argv[6]) if len(sys.argv)>6 else 1500; starts=int(sys.argv[7]) if len(sys.argv)>7 else 20; os.makedirs(out,exist_ok=True); t=time.time()
    J=[(f,n,old,out,i,steps,starts) for i in(8,7,2,1,0,6,5,4,3) for n in R]; J=[j for j in J if not os.path.exists(f'{out}/{j[1]}_{j[4]}.npz')]
    with Pool(int(w)) as p: bad=[r for r in p.imap_unordered(job,J) if r[1]]
    for n,e in bad: print('FAILED',n,e)
    if bad: sys.exit(1)
    G=[float(np.load(f'{out}/{n}_{i}.npz')['gap']) for n in R for i in range(7)]; print(len(R),'rivers,',len(R)*9,'models ready; largest difference from the saved experiment 2 score',np.nanmax(G) if not np.isnan(G).all() else 'not compared (development)')
    for i,k in enumerate(NAMES): o=[np.load(f'{out}/{n}_{i}.npz') for n in R]; print(f'{k:14s} test bits {np.mean([x["test"].mean() for x in o]):.4f}  training seconds {np.mean([float(x["seconds"]) for x in o]):.0f}')
    print(f'{time.time()-t:.0f} s')
