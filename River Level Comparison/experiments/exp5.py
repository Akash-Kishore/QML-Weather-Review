"""Experiment 5, steps 2-4 (RULES-5.md): hardware error, circuit runs, equal storage. No torch here. python -B exp5.py fitdir outdir workers"""
import os,sys,time,glob,traceback; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import numpy as np
from exp5_core import exact,replay
from circuits import *; from series import boot,label,L,WARM
ID={n:i for i,n in enumerate(['quantum 2','quantum 3','quantum 4','classical 2','classical 3','classical 4','classical 5','classical 9','classical 16'])}
HS=(0,1,2,3,4,5,6,7,8,10,12,14,16,20,24); AS=(1,4,16); RUNS=[10**k for k in range(2,8)]; DEV=['no error','ion trap','superconducting good']
def river(a):
    d_,out,n,idx=a; t0=time.time()
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); F={k:dict(np.load(f'{d_}/{n}_{i}.npz')) for k,i in ID.items()}; o=F['quantum 2']; va,te,share=o['va'].astype(np.int64),o['te'].astype(np.int64),o['share']; r=dict(blocks=o['blocks']); gap=0
        for k in ID: r['full '+k]=exact(F[k]['T'],F[k]['b0'],F[k]['e'],te); gap=max(gap,np.abs(r['full '+k]-F[k]['test']).max())
        for q in(2,3,4):
            C=Circuit(pad(F[f'quantum {q}']['K'],share)); b0,e=start(q); N={s:C.step(v) for s,v in SETTINGS.items()}
            for s in SETTINGS: r[f'noise {q} {s}']=exact(N[s],b0,e,te)
            gap=max(gap,np.abs(r[f'noise {q} no error']-r[f'full quantum {q}']).max())
            for si,s in enumerate(DEV):
                P={(h,w):replay(N[s],b0,e,x,h) for h in HS for w,x in enumerate((va,te))}
                for ri,R in enumerate(RUNS):
                    best=(9e9,)
                    for hi,h in enumerate(HS):
                        g=np.random.default_rng([5,idx,q,si,ri,hi]); kept,B=[],[]
                        for w,x in enumerate((va,te)):
                            K,p=P[h,w]; M=g.binomial(R,K.clip(0,1)); c=g.multinomial(M,p); y=x[:,WARM:,None]; B.append([-np.log2((np.take_along_axis(c,y,2)[...,0]+A*share[y[...,0]])/(M+A)) for A in AS]); kept.append(M)
                        for ai in range(len(AS)):
                            v=B[0][ai].mean()
                            if v<best[0]: best=(v,h,AS[ai],B[1][ai].mean(1),np.median(kept[1]),(kept[1]==0).mean())
                    r[f'runs {q} {s} {R}']=best[3]; r[f'info {q} {s} {R}']=np.array([best[1],best[2],best[4],best[5]])
        assert gap<1e-6,f'scores do not match: {gap}'; assert all(np.isfinite(v).all() for v in r.values()); r['seconds']=time.time()-t0; np.savez(f'{out}/{n}.tmp.npz',**r); os.replace(f'{out}/{n}.tmp.npz',f'{out}/{n}.npz'); return n,None
    except Exception: return n,traceback.format_exc()
def report(out,R):
    O=[dict(np.load(f'{out}/{n}.npz')) for n in R]; col=[k for k in O[0] if k.split()[0] in('full','noise','runs')]; V=[np.stack([o[c] for c in col],1) for o in O]; M=np.array([v.mean(0) for v in V]); B=boot(V,[o['blocks'] for o in O]); n=len(R); at=col.index
    def row(q,c): d=M[:,at(q)]-M[:,at(c)]; lo,hi=np.quantile(B[:,at(q)]-B[:,at(c)],[.025,.975]); w=int((d<0).sum()); return f'{M[:,at(q)].mean():.4f} against {M[:,at(c)].mean():.4f}  {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n}  {label(1,[d.mean()],[lo],[hi],[w],n)}'
    print(f'{n} rivers, {sum(map(len,V))} test windows. Bits per 3-hour step, lower is better.\n\n5D same stored numbers, no error, unlimited runs'); [print(f'  quantum {q} against classical {c} ({q*q-1} numbers each): '+row(f'full quantum {q}',f'full classical {c}')) for q,c in((2,4),(3,9),(4,16))]
    print('  all memories: '+', '.join(f'{k} {M[:,at("full "+k)].mean():.4f}' for k in ID)); print('\n5B hardware error, unlimited runs, against the noise-free classical memory with the same number of states')
    for q in(2,3,4): print(f' {q} states'); [print(f'  {s:22s}'+row(f'noise {q} {s}',f'full classical {q}')) for s in SETTINGS]
    print('\n5C circuit runs per forecast, against the exact classical memory with the same number of states')
    for q in(2,3,4):
        for s in DEV:
            print(f' {q} states, {s}')
            for r in RUNS: I=np.array([o[f'info {q} {s} {r}'] for o in O]); print(f'  {r:>10,d} runs  '+row(f'runs {q} {s} {r}',f'full classical {q}')+f' | steps replayed {I[:,0].mean():.1f} ({I[:,0].min():.0f}-{I[:,0].max():.0f}), kept runs (median) {np.median(I[:,2]):.0f}, forecasts with none kept {I[:,3].mean():.1%}')
    print('\nby river, bits at 2 states: classical 2, quantum exact, then runs 100 to 10,000,000 without error'); [print(f'{a:14s}'+' '.join(f'{m[at(c)]:.3f}' for c in ['full classical 2','full quantum 2']+[f'runs 2 no error {r}' for r in RUNS])) for a,m in zip(R,M)]; np.savez(f'{out}/../summary.npz',M=M,B=B,col=col,rivers=R)
if __name__=='__main__':
    from multiprocessing import Pool
    d_,out,w=sys.argv[1:4]; R=sorted({os.path.basename(f)[:-6] for f in glob.glob(f'{d_}/*_0.npz')}); os.makedirs(out,exist_ok=True); t=time.time(); J=[(d_,out,n,i) for i,n in enumerate(R)]; J=[j for j in J if not os.path.exists(f'{out}/{j[2]}.npz')]
    with Pool(int(w)) as p: bad=[r for r in p.imap_unordered(river,J) if r[1]]
    for n,e in bad: print('FAILED',n,e)
    if bad: sys.exit(1)
    report(out,R); print(f'\nall {len(R)} rivers finished, {time.time()-t:.0f} s')
