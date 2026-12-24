"""Exact rerun of saved experiment 4 jobs. python -B verify_exp4_rerun.py features.npz exp4dir tmpdir"""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,numpy as np,exp4_final as E
if __name__=='__main__':
    from multiprocessing import Pool
    f,d,t=sys.argv[1:4]; os.makedirs(t,exist_ok=True); A=E.names(f); J=[(f,A[i],i,k,c,1500,t) for i,k,c in((3,'quantum',0),(28,'quantum',3),(2,'no-entangle',1),(35,'no-entangle',0),(17,'network',1),(39,'network',3))]
    with Pool(6) as p: r=p.map(E.job,J,chunksize=1)
    for (tag,e),j in zip(r,J): assert e is None,e; a,b=np.load(f'{d}/{tag}.npz'),np.load(f'{t}/{tag}.npz'); print(tag,'saved',os.path.getmtime(f'{d}/{tag}.npz')//60%1440,'largest difference',max(float(np.abs(a[k]-b[k]).max()) for k in a.files if k!='seconds'))
