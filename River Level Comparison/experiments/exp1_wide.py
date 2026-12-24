import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,warnings,itertools,numpy as np
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
D=sys.argv[1]; Z=np.load(D+'/rivers.npz'); ALL=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']; SIZES=(100,1000); DRAWS=20
BW=(.03,.06,.1,.15,.2,.3,.6); GA=(.003,.01,.05,.2,.8,3.2); CS=(.3,3,30,300)
def load(n):
    X,z,sp,t,h=[Z[f'{n}_{k}'] for k in('X','z','split','t','high')]; m=X[:,0]<h; X,z,sp,t=X[m],z[m],sp[m],t[m]; y=(z>=h).astype(int); tr=sp<2
    U=np.stack([(np.searchsorted(np.sort(X[tr,j]),X[:,j],'left')+np.searchsorted(np.sort(X[tr,j]),X[:,j],'right'))/tr.sum()-1 for j in range(6)],1)
    return X,U,y,t,tr
def events(t,y): p=t[y==1]; return 0 if len(p)==0 else 1+int((np.diff(p)>72).sum())
KEEP=[n for n in ALL if (lambda a:events(a[3][a[4]],a[2][a[4]])>=5 and events(a[3][~a[4]],a[2][~a[4]])>=5)(load(n))]
B=1-2*((np.arange(64)[:,None]>>np.arange(6))&1); PQ=list(itertools.combinations(range(6),2)); BP=np.stack([B[:,a]*B[:,b] for a,b in PQ],1)
Hd=np.array([[1]]); 
for _ in range(6): Hd=np.kron(Hd,np.array([[1,1],[1,-1]])/np.sqrt(2))
def state(U,c,ent):
    ph=c*U@B.T
    if ent: ph=ph+c*c*np.stack([U[:,a]*U[:,b] for a,b in PQ],1)@BP.T
    E=np.exp(1j*ph); s=E/8; return E*(s@Hd)
def kern(kind,p,A,Bm): 
    if kind=='rbf': return np.exp(-p*((A**2).sum(1)[:,None]+(Bm**2).sum(1)-2*A@Bm.T))
    return np.abs(state(A,p,kind=='quantum')@state(Bm,p,kind=='quantum').conj().T)**2
def job(a):
    from sklearn.svm import SVC; from sklearn.metrics import average_precision_score as AP; from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression as LR; from sklearn.ensemble import HistGradientBoostingClassifier as G
    n,size,draw=a; X,U,y,t,tr=load(n); r=np.random.default_rng([ALL.index(n),size,draw]); P,Q=np.flatnonzero(tr&(y==1)),np.flatnonzero(tr&(y==0))
    k=min(size//2,len(P)); I=np.r_[r.choice(P,k,False),r.choice(Q,size-k,False)]; r.shuffle(I); yl=y[I]; te=np.flatnonzero(~tr); g=t[I]//168
    folds=[f for f in StratifiedGroupKFold(3,shuffle=True,random_state=draw).split(I,yl,g) if 0<yl[f[0]].sum()<len(f[0]) and yl[f[1]].sum()>0]
    out={}; pick={}
    def best(cands): s=[np.mean(c[1]) for c in cands]; return cands[int(np.argmax(s))][0]
    for kind,grid in(('quantum',BW),('no-entangle',BW),('rbf',GA)):
        c=[]
        for p in grid:
            K=kern(kind,p,U[I],U[I])
            for C in CS: c.append(((p,C),[AP(yl[v],SVC(C=C,kernel='precomputed',class_weight='balanced').fit(K[np.ix_(f,f)],yl[f]).decision_function(K[np.ix_(v,f)])) for f,v in folds]))
        p,C=best(c); K=kern(kind,p,U[I],U[I]); Kt=kern(kind,p,U[te],U[I]); out[kind]=SVC(C=C,kernel='precomputed',class_weight='balanced').fit(K,yl).decision_function(Kt); pick[kind]=(p,C)
        if kind=='quantum' and size==100:
            Ks=r.binomial(1000,K.clip(0,1))/1000; Ks=np.triu(Ks,1); Ks=Ks+Ks.T+np.eye(len(I)); out['quantum, 1,000 shots']=SVC(C=C,kernel='precomputed',class_weight='balanced').fit(Ks,yl).decision_function(r.binomial(1000,Kt.clip(0,1))/1000)
    mk={'logistic':[(C,lambda C=C:LR(C=C,class_weight='balanced',max_iter=2000)) for C in(.1,1,10)],
        'trees':[((l,m),lambda l=l,m=m:G(max_leaf_nodes=l,max_iter=m,learning_rate=.1,min_samples_leaf=5,class_weight='balanced',early_stopping=False,random_state=0)) for l in(3,7) for m in(50,150)]}
    for kind,gr in {}.items():
        f_=best([(b,[AP(yl[v],b().fit(U[I][f],yl[f]).decision_function(U[I][v])) for f,v in folds]) for _,b in gr]); out[kind]=f_().fit(U[I],yl).decision_function(U[te])
    out['level now']=X[te,0]; out['level + trend']=X[te,0]+8*np.maximum(X[te,1],0)
    return n,size,draw,{k:v.astype('f4') for k,v in out.items()},{k:AP(y[te],v) for k,v in out.items()},pick
def boot(a):
    seed,reps,S,ks,yt,bl=a; r=np.random.default_rng(seed); res=np.zeros((reps,len(ks)))
    for b in range(reps):
        for n in [KEEP[i] for i in r.integers(0,len(KEEP),len(KEEP))]:
            w=np.bincount(r.integers(0,bl[n].max()+1,bl[n].max()+1),minlength=bl[n].max()+1)[bl[n]].astype(float); d=r.integers(DRAWS)
            if (w*yt[n]).sum()==0: w[:]=1
            for j,k in enumerate(ks):
                o=S[n][d][k]; ww=w[o]; tp=np.cumsum(ww*yt[n][o]); res[b,j]+=(ww*yt[n][o]*tp/np.maximum(np.cumsum(ww),1e-9)).sum()/tp[-1]/len(KEEP)
    return res
if __name__=='__main__':
    t0=time.time(); print('rivers kept',KEEP,flush=True); rows=[]; jobs=[(n,s,d) for s in SIZES[::-1] for n in KEEP for d in range(DRAWS)]
    with ProcessPoolExecutor(4) as ex:
        R=list(ex.map(job,jobs,chunksize=2)); print('fits done',round(time.time()-t0),'s',flush=True)
        ks=['quantum','no-entangle','rbf','level now','level + trend']; meta={n:load(n) for n in KEEP}; yt={n:m[2][~m[4]] for n,m in meta.items()}; bl={n:np.unique(m[3][~m[4]]//336,return_inverse=True)[1] for n,m in meta.items()}
        for s in SIZES:
            kk=ks+(['quantum, 1,000 shots'] if s==100 else []); S={n:[None]*DRAWS for n in KEEP}; A=np.zeros((len(KEEP),DRAWS,len(kk)))
            for n,z,d,o,ap,p in R:
                if z==s: S[n][d]={k:np.argsort(-o[k],kind='stable') for k in kk}; A[KEEP.index(n),d]=[ap[k] for k in kk]
            b=np.concatenate(list(ex.map(boot,[(i,143,S,kk,yt,bl) for i in range(14)]))); m=A.mean(1)
            print(f'\n=== {s} labelled cases: mean average precision, and quantum minus control [95%], rivers where quantum is better')
            for j,k in enumerate(kk):
                q=np.quantile(b[:,0]-b[:,j],[.025,.975]); print(f'{k:22s} {m[:,j].mean():.4f}  '+('' if j==0 else f'{m[:,0].mean()-m[:,j].mean():+.4f} [{q[0]:+.4f},{q[1]:+.4f}] {(m[:,0]>m[:,j]).sum()}/{len(KEEP)}')+'   by river '+' '.join(f'{v:.3f}' for v in m[:,j]))
            np.savez(f'{D}/exp1_wide_{s}.npz',ap=A,models=kk,rivers=KEEP,boot=b)
            if s==100:
                c=[p['quantum'] for n,z,d,o,ap,p in R if z==s]; print('quantum settings chosen',{str(x):c.count(x) for x in sorted(set(c))})
                T=np.mean([len(v) for v in yt.values()]); print('kernel circuit runs at 1,000 shots: training',99*100//2*1000,'| one river of test years about',int(T*100*1000),'| per forecast',100*1000)
    print('total',round(time.time()-t0),'s')
