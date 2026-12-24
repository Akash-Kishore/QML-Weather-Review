"""Independent check of experiment 1: gate-by-gate circuit, scikit-learn scores, separate table. python -B verify_exp1_score.py features.npz exp1dir workers"""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,time,warnings,numpy as np; warnings.filterwarnings('ignore')
def one(psi,G,q): return np.moveaxis(np.tensordot(G,psi,(1,q+1)),0,q+1)
def rz(psi,th,q): sh=[len(th)]+[1]*6; a=[slice(None)]*7; psi=psi.copy(); a[q+1]=slice(0,1); psi[tuple(a)]*=np.exp(-.5j*th).reshape(sh); a[q+1]=slice(1,2); psi[tuple(a)]*=np.exp(.5j*th).reshape(sh); return psi
def cnot(psi,c,t): a=[slice(None)]*7; a[c+1]=1; psi=psi.copy(); psi[tuple(a)]=np.flip(psi[tuple(a)],axis=t+1-(1 if c<t else 0)); return psi
def circuit(U,c,ent):
    psi=np.zeros((len(U),)+(2,)*6,complex); psi[:,0,0,0,0,0,0]=1; Hg=np.array([[1,1],[1,-1]])/2**.5
    for _ in range(2):
        for q in range(6): psi=one(psi,Hg,q)
        for q in range(6): psi=rz(psi,-2*c*U[:,q],q)
        if ent:
            for a in range(6):
                for b in range(a+1,6): psi=cnot(rz(cnot(psi,a,b),-2*c*c*U[:,a]*U[:,b],b),a,b)
    return psi.reshape(len(U),64)
def work(a):
    f,out,n,idx,size,d=a
    from sklearn.svm import SVC; from sklearn.metrics import average_precision_score as AP; from sklearn.metrics.pairwise import rbf_kernel; from sklearn.model_selection import StratifiedGroupKFold as SG; from sklearn.linear_model import LogisticRegression as LR; from sklearn.ensemble import HistGradientBoostingClassifier as HG; from scipy.stats import rankdata
    F=np.load(f); high=float(F[n+'_high']); X,z,sp,t=[F[f'{n}_{k}'] for k in('X','z','split','t')]; keep=X[:,0]<high; X,z,sp,t=X[keep],z[keep],sp[keep],t[keep]; y=(z>=high)*1; early=sp!=2; U=np.empty_like(X)
    for j in range(6):
        s=X[early,j]; U[early,j]=2*(rankdata(s)-.5)/len(s)-1; w=X[~early,j]; U[~early,j]=np.array([(s<v).sum()+(s<=v).sum() for v in w])/len(s)-1
    r=np.random.default_rng([idx,size,d]); P,N=np.flatnonzero(early&(y==1)),np.flatnonzero(early&(y==0)); k=min(size//2,len(P)); I=np.concatenate([r.choice(P,k,False),r.choice(N,size-k,False)]); r.shuffle(I); assert early[I].all(); yl=y[I]; te=np.flatnonzero(~early)
    folds=[(p,q) for p,q in SG(3,shuffle=True,random_state=d).split(I,yl,t[I]//168) if 0<yl[p].sum()<len(p) and yl[q].sum()>0]; res={}; score={}
    for kind,grid in(('quantum',(.03,.06,.1,.15,.2,.3,.6,1.2)),('no-entangle',(.03,.06,.1,.15,.2,.3,.6,1.2)),('rbf',(.003,.01,.05,.2,.8,3.2))):
        ker=(lambda p,A,B:rbf_kernel(A,B,gamma=p)) if kind=='rbf' else (lambda p,A,B:np.abs(circuit(A,p,kind=='quantum').conj()@circuit(B,p,kind=='quantum').T)**2); top=(-1,)
        for p in grid:
            K=ker(p,U[I],U[I])
            for C in(.3,3,30,300):
                m=np.mean([AP(yl[v],SVC(C=C,kernel='precomputed',class_weight='balanced').fit(K[q][:,q],yl[q]).decision_function(K[v][:,q])) for q,v in folds])
                if m>top[0]: top=(m,p,C)
        _,p,C=top; score[kind]=SVC(C=C,kernel='precomputed',class_weight='balanced').fit(ker(p,U[I],U[I]),yl).decision_function(ker(p,U[te],U[I]))
    def tune(ms):
        m=[np.mean([AP(yl[v],g().fit(U[I[q]],yl[q]).decision_function(U[I[v]])) for q,v in folds]) for g in ms]; return ms[int(np.argmax(m))]().fit(U[I],yl).decision_function(U[te])
    score['logistic']=tune([lambda C=C:LR(C=C,class_weight='balanced',max_iter=2000) for C in(.01,.1,1,10,100)]); score['trees']=tune([lambda l=l,m=m:HG(max_leaf_nodes=l,max_iter=m,learning_rate=.1,min_samples_leaf=5,class_weight='balanced',early_stopping=False,random_state=0) for l in(3,7) for m in(50,150)])
    score['level now']=X[te,0]; score['level + trend']=X[te,0]+8*np.where(X[te,1]>0,X[te,1],0); S=np.load(f'{out}/{n}_{size}.npz'); saved=S['ap'][d,:7]; mine=np.array([AP(y[te],np.round(v,10)) for v in score.values()])
    R=[k[:-5] for k in F.files if k.endswith('_high')]; tt=[F[g+'_t'][F[g+'_split']==2] for g in R]; lo=min(v.min() for v in tt)//336; nb=max(v.max() for v in tt)//336-lo+1; g=np.random.default_rng(1); W=g.multinomial(nb,np.full(nb,1/nb),2000); D=g.integers(20,size=(2000,len(R))); e=0
    for b in np.flatnonzero(D[:,idx]==d)[:15]: w=W[b][t[te]//336-lo]; e=max(e,max(abs(AP(y[te],np.round(v,10),sample_weight=w)-S['boot'][b,j]) for j,v in enumerate(score.values())))
    return n,size,d,np.abs(mine-saved).max(),e
if __name__=='__main__':
    from multiprocessing import Pool
    f,out,w=sys.argv[1],sys.argv[2],int(sys.argv[3]); t0=time.time(); R=[k[:-5] for k in np.load(f).files if k.endswith('_high')]; pick=[(3,100,0),(14,100,7),(27,100,19),(36,100,11),(9,50,4),(31,50,13),(20,250,2),(6,1000,5),(33,1000,16)]
    with Pool(w) as p:
        for q in p.imap_unordered(work,[(f,out,R[i],i,s,d) for i,s,d in pick]): print('refit',*q[:3],'largest difference in score',f'{q[3]:.1e}','in resampled score',f'{q[4]:.1e}'); assert q[3]<1e-2 and q[4]<1e-2  # single refits can differ by up to 0.008 through SVM solver tolerance (measured in verify_exp1_solver.py; averages move by at most 0.0002)
    K=['quantum','no-entangle','rbf','logistic','trees','level now','level + trend']
    for s in(50,100,250,1000):
        A=np.array([np.load(f'{out}/{n}_{s}.npz')['ap'].mean(axis=0)[:7] for n in R]); B=np.array([np.load(f'{out}/{n}_{s}.npz')['boot'][:,:7] for n in R]); print(f'\n{s} cases',dict(zip(K,A.mean(0).round(4))),'missing resamples',int(np.isnan(B).sum())); labs=[]
        for seed in range(12):
            rr=np.random.default_rng(1000+seed); M=np.array([np.nanmean(B[rr.integers(0,40,40),b],axis=0) for b in range(2000)]); d=M[:,[0]]-M[:,1:]; lo,hi=np.percentile(d,2.5,axis=0),np.percentile(d,97.5,axis=0); win=(A[:,[0]]>A[:,1:]).sum(0)
            labs.append('helps' if (lo>0).all() and (win>=30).all() else 'hurts' if ((hi<0)&(40-win>=30)).any() else 'no clear difference')
            if seed==0: [print(f'   minus {k:14s}{A[:,0].mean()-A[:,j+1].mean():+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}] {win[j]}/40') for j,k in enumerate(K[1:])]
            if seed==11: print('   labels over 12 other resampling seeds',{l:labs.count(l) for l in set(labs)})
    print(f'{time.time()-t0:.0f} s')
