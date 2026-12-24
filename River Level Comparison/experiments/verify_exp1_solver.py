"""How much does the SVM solver's stopping tolerance matter? Refit saved choices at the default (1e-3) and a 10,000 times stricter tolerance. python -B verify_exp1_solver.py features.npz exp1dir workers"""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import sys,time,numpy as np, exp1_final as E, verify_exp1_score as V
def work(a):
    f,out,n,i,size,draws=a; from sklearn.svm import SVC; from sklearn.metrics import average_precision_score as AP; from sklearn.metrics.pairwise import rbf_kernel as rk
    X,U,y,t,tr=E.load(f,n); S=np.load(f'{out}/{n}_{size}.npz'); te=np.flatnonzero(~tr); P,Q=np.flatnonzero(tr&(y==1)),np.flatnonzero(tr&(y==0)); o=[]
    for d in draws:
        r=np.random.default_rng([i,size,d]); k=min(size//2,len(P)); I=np.r_[r.choice(P,k,False),r.choice(Q,size-k,False)]; r.shuffle(I)
        for j,(_,p,C) in enumerate(S['pick'][3*d:3*d+3]):
            kd=E.KS[j]; q=[]
            for own in(0,1):
                if own==0: K,T=E.kern(kd,p,U[I],U[I]),E.kern(kd,p,U[te],U[I])
                elif kd=='rbf': K,T=rk(U[I],U[I],gamma=p),rk(U[te],U[I],gamma=p)
                else: A,B=V.circuit(U[I],p,kd=='quantum'),V.circuit(U[te],p,kd=='quantum'); K,T=np.abs(A.conj()@A.T)**2,np.abs(B.conj()@A.T)**2
                for tol in(1e-3,1e-7): q.append(AP(y[te],np.round(SVC(C=C,kernel='precomputed',class_weight='balanced',tol=tol).fit(K,y[I]).decision_function(T),10)))
            o.append((n,size,d,j,p,C,S['ap'][d,j],*q))
    return o
if __name__=='__main__':
    from multiprocessing import Pool
    f,out,w=sys.argv[1],sys.argv[2],int(sys.argv[3]); R=E.names(f); t0=time.time()
    J=[(f,out,n,i,s,[d]) for i,n in enumerate(R) for s in(50,100,250) for d in(2,13)]
    with Pool(w) as p: o=[q for r in p.imap_unordered(work,J) for q in r]
    v=np.array([q[6:] for q in o]); kind=np.array([q[3] for q in o]); size=np.array([q[1] for q in o]); print(len(o),'refits; saved result reproduced exactly by the same code:',np.abs(v[:,0]-v[:,1]).max())
    for j in range(3): m=kind==j; print(f'{E.KS[j]:12s} other kernel code, default tolerance: largest {np.abs(v[m,3]-v[m,0]).max():.1e}; other kernel code, strict: largest {np.abs(v[m,4]-v[m,2]).max():.1e}; default minus strict: mean {np.mean(v[m,0]-v[m,2]):+.1e}, largest {np.abs(v[m,0]-v[m,2]).max():.1e}')
    for s in(50,100,250): g=lambda c:[(v[(kind==0)&(size==s),c].mean()-v[(kind==j)&(size==s),c].mean()).round(5) for j in(1,2)]; print(s,'quantum minus no-entangle, quantum minus rbf: default',g(0),'strict',g(2))
    for q in o:
        if q[0]=='13309220' and q[1]==250 and q[2]==2: print('the mismatch case',E.KS[q[3]],q[4:])
    print(f'{time.time()-t0:.0f} s')
