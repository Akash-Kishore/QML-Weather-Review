"""Experiment 6 (RULES-6.md): train memories with a chosen definition of the symbols, using the locked code of experiments 2 and 5.
python -B exp6_fit.py hourly.npz outdir workers original|wide|narrow [rivers|all] [steps] [starts]"""
import os,sys,time; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import numpy as np, series, exp5_fit
DEF={'original':(.02,.75),'wide':(.05,.90),'narrow':(.01,.50)}
def job(a):
    s,q=DEF[a[1]]; series.STEADY=s; exp5_fit.big_rise=lambda c:float(np.quantile(c[c>s],q)); return exp5_fit.job(a[0])
if __name__=='__main__':
    from multiprocessing import Pool
    f,out,w,name=sys.argv[1:5]; R=[k[:-3] for k in np.load(f).files if k.endswith('_t0')]; R=R if len(sys.argv)<6 or sys.argv[5]=='all' else sys.argv[5].split(','); steps=int(sys.argv[6]) if len(sys.argv)>6 else 1500; starts=int(sys.argv[7]) if len(sys.argv)>7 else 20; os.makedirs(out,exist_ok=True); t=time.time()
    use=(8,7,2,1,6,5,4,0,3) if name=='original' else (2,1,5,4,0,3); J=[((f,n,'none',out,i,steps,starts),name) for i in use for n in R if not os.path.exists(f'{out}/{n}_{i}.npz')]
    with Pool(int(w)) as p: bad=[r for r in p.imap_unordered(job,J) if r[1]]
    for n,e in bad: print('FAILED',n,e)
    if bad: sys.exit(1)
    print(name,DEF[name],len(R),'rivers,',len(R)*len(use),'models ready,',f'{time.time()-t:.0f} s')
