"""Experiment 1, repeat on fresh rivers (RULES-1-4-FINAL.md). python -B exp1_final.py features.npz outdir workers [rivers|all] [draws]"""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
import sys,time,warnings,itertools,traceback,numpy as np
warnings.filterwarnings('ignore'); SIZES=(50,100,250,1000); DRAWS=20; REPS=2000; BLOCK=336
BW=(.03,.06,.1,.15,.2,.3,.6,1.2); GA=(.003,.01,.05,.2,.8,3.2); CS=(.3,3,30,300); KS=['quantum','no-entangle','rbf','logistic','trees','level now','level + trend']; SHOT='quantum, 1,000 shots'
names=lambda f:[k[:-5] for k in np.load(f).files if k.endswith('_high')]
def load(f,n):
    Z=np.load(f); X,z,sp,t,h=[Z[f'{n}_{k}'] for k in('X','z','split','t','high')]; m=X[:,0]<h; X,z,sp,t=X[m],z[m],sp[m],t[m]; y=(z>=h).astype(int); tr=sp<2
    U=np.stack([(np.searchsorted(np.sort(X[tr,j]),X[:,j],'left')+np.searchsorted(np.sort(X[tr,j]),X[:,j],'right'))/tr.sum()-1 for j in range(6)],1); return X,U,y,t,tr
B=1-2*((np.arange(64)[:,None]>>np.arange(6))&1); PQ=list(itertools.combinations(range(6),2)); BP=np.stack([B[:,a]*B[:,b] for a,b in PQ],1); Hd=np.array([[1]])
for _ in range(6): Hd=np.kron(Hd,np.array([[1,1],[1,-1]])/np.sqrt(2))
def state(U,c,ent):
    ph=c*U@B.T
    if ent: ph=ph+c*c*np.stack([U[:,a]*U[:,b] for a,b in PQ],1)@BP.T
    E=np.exp(1j*ph); s=E/8; return E*(s@Hd)
def kern(kind,p,A,Bm):
    if kind=='rbf': return np.exp(-p*((A**2).sum(1)[:,None]+(Bm**2).sum(1)-2*A@Bm.T))
    return np.abs(state(A,p,kind=='quantum')@state(Bm,p,kind=='quantum').conj().T)**2
def plan(f):
    """shared random numbers of the 2,000 resamples: calendar-block weights and which label draw each river uses"""
    Z=np.load(f); R=names(f); lo=min(Z[n+'_t'][Z[n+'_split']==2].min() for n in R)//BLOCK; hi=max(Z[n+'_t'].max() for n in R)//BLOCK; k=hi-lo+1; r=np.random.default_rng(1); return lo,r.multinomial(k,np.full(k,1/k),REPS),r.integers(DRAWS,size=(REPS,len(R)))
def wap_():
    from numba import njit
    @njit(cache=True)
    def wap(y,g,w):                                    # weighted average precision; y, w sorted by falling score, g marks the last row of each group of equal scores
        tp=0.; al=0.; last=0.; s=0.
        for i in range(len(y)):
            al+=w[i]; tp+=w[i]*y[i]
            if g[i] and al>0: s+=(tp-last)*tp/al; last=tp
        return s/tp if tp>0 else np.nan
    return wap
def job(a):
    f,n,idx,size,out,draws=a; tag=f'{n}_{size}'; t0=time.time()
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); wap=wap_()
        from sklearn.svm import SVC; from sklearn.metrics import average_precision_score as AP; from sklearn.model_selection import StratifiedGroupKFold; from sklearn.linear_model import LogisticRegression as LR; from sklearn.ensemble import HistGradientBoostingClassifier as G
        X,U,y,t,tr=load(f,n); te=np.flatnonzero(~tr); yt=y[te].astype(float); P,Q=np.flatnonzero(tr&(y==1)),np.flatnonzero(tr&(y==0)); lo,W,D=plan(f); wb=W[:,t[te]//BLOCK-lo].astype(float); kk=KS+([SHOT] if size==100 else []); ap=np.zeros((draws,len(kk))); boot=np.full((REPS,len(kk)),np.nan); pick=[]; npos=0
        mk={'logistic':[lambda C=C:LR(C=C,class_weight='balanced',max_iter=2000) for C in(.01,.1,1,10,100)],'trees':[lambda l=l,m=m:G(max_leaf_nodes=l,max_iter=m,learning_rate=.1,min_samples_leaf=5,class_weight='balanced',early_stopping=False,random_state=0) for l in(3,7) for m in(50,150)]}; sv=lambda C:SVC(C=C,kernel='precomputed',class_weight='balanced')
        for d in range(draws):
            r=np.random.default_rng([idx,size,d]); k=min(size//2,len(P)); I=np.r_[r.choice(P,k,False),r.choice(Q,size-k,False)]; r.shuffle(I); yl=y[I]; npos=k; g=t[I]//168
            folds=[q for q in StratifiedGroupKFold(3,shuffle=True,random_state=d).split(I,yl,g) if 0<yl[q[0]].sum()<len(q[0]) and yl[q[1]].sum()>0]; assert folds,'no usable tuning fold'; o={}; best=lambda c:c[int(np.argmax([np.mean(s) for _,s in c]))][0]
            for kind,grid in(('quantum',BW),('no-entangle',BW),('rbf',GA)):
                c=[]
                for p in grid:
                    K=kern(kind,p,U[I],U[I])
                    for C in CS: c.append(((p,C),[AP(yl[v],sv(C).fit(K[np.ix_(q,q)],yl[q]).decision_function(K[np.ix_(v,q)])) for q,v in folds]))
                p,C=best(c); K=kern(kind,p,U[I],U[I]); Kt=kern(kind,p,U[te],U[I]); o[kind]=sv(C).fit(K,yl).decision_function(Kt); pick.append((KS.index(kind),p,C))
                if kind=='quantum' and size==100: Ks=np.triu(r.binomial(1000,K.clip(0,1))/1000,1); Ks=Ks+Ks.T+np.eye(len(I)); o[SHOT]=sv(C).fit(Ks,yl).decision_function(r.binomial(1000,Kt.clip(0,1))/1000)
            for kind,gr in mk.items(): b=best([(q_,[AP(yl[v],q_().fit(U[I][q],yl[q]).decision_function(U[I][v])) for q,v in folds]) for q_ in gr]); o[kind]=b().fit(U[I],yl).decision_function(U[te])
            o['level now']=X[te,0]; o['level + trend']=X[te,0]+8*np.maximum(X[te,1],0); mine=np.flatnonzero(D[:,idx]==d)
            for j,k_ in enumerate(kk):
                s=np.round(o[k_].astype(float),10); assert np.isfinite(s).all(); q=np.argsort(-s,kind='stable'); e=np.r_[s[q][1:]!=s[q][:-1],True]; ys=yt[q]; ap[d,j]=wap(ys,e,np.ones(len(q)))
                if d==0: assert abs(ap[d,j]-AP(y[te],s))<1e-9,'average precision disagrees with scikit-learn'
                for b_ in mine: boot[b_,j]=wap(ys,e,wb[b_][q])
        assert np.isfinite(ap).all(); np.savez(f'{out}/{tag}.tmp.npz',ap=ap,boot=boot,pick=np.array(pick),npos=npos,ntest=len(te),seconds=time.time()-t0); os.replace(f'{out}/{tag}.tmp.npz',f'{out}/{tag}.npz'); return tag,None
    except Exception: return tag,traceback.format_exc()
def report(f,out,R):
    nr=len(R); r=np.random.default_rng(2); pickr=r.integers(nr,size=(REPS,nr)); need=.75*nr
    for s in SIZES:
        O=[dict(np.load(f'{out}/{n}_{s}.npz')) for n in R]; kk=KS+([SHOT] if s==100 else []); m=np.array([o['ap'].mean(0) for o in O]); Bt=np.stack([o['boot'] for o in O],1); b=np.nanmean(Bt[np.arange(REPS)[:,None],pickr],1); H=[]
        print(f"\n=== {s} labelled cases ({np.mean([o['npos'] for o in O]):.0f} positive on average): mean average precision, higher is better")
        for j,k in enumerate(kk):
            if j: lo,hi=np.quantile(b[:,0]-b[:,j],[.025,.975]); w=int((m[:,0]>m[:,j]).sum()); (H.append((lo,hi,w)) if k!=SHOT else None)
            print(f'{k:22s}{m[:,j].mean():.4f}  '+('' if j==0 else f'quantum minus this {m[:,0].mean()-m[:,j].mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{nr}'))
        print('label:','HELPS' if all(l>0 and w>=need for l,h,w in H) else 'HURTS' if any(h<0 and nr-w>=need for l,h,w in H) else 'NO CLEAR DIFFERENCE'); p=np.concatenate([o['pick'] for o in O]); c=p[p[:,0]==0,1]; print('quantum bandwidth chosen',{float(x):int((c==x).sum()) for x in BW}); np.savez(f'{out}/summary_{s}.npz',ap=m,boot=b,models=kk,rivers=R)
        if s==100: M100=m
    print('\nby river at 100 cases: '+', '.join(KS)); [print(f'{n:12s}'+' '.join(f'{v:.3f}' for v in M100[i,:7])) for i,n in enumerate(R)]
if __name__=='__main__':
    from multiprocessing import Pool
    f,out,w=sys.argv[1],sys.argv[2],int(sys.argv[3]); ALL=names(f); R=ALL if len(sys.argv)<5 or sys.argv[4]=='all' else sys.argv[4].split(','); draws=int(sys.argv[5]) if len(sys.argv)>5 else DRAWS; os.makedirs(out,exist_ok=True); t=time.time()
    J=[(f,n,ALL.index(n),s,out,draws) for s in SIZES[::-1] for n in R]; todo=[j for j in J if not os.path.exists(f'{out}/{j[1]}_{j[3]}.npz')]
    with Pool(w) as p: bad=[r for r in p.imap_unordered(job,todo) if r[1]]
    for n,e in bad: print('FAILED',n,e)
    if bad: sys.exit(1)
    report(f,out,R); sec={s:round(float(np.mean([np.load(f'{out}/{n}_{s}.npz')['seconds'] for n in R]))) for s in SIZES}; print(f'\nall {len(J)} jobs finished; seconds per river {sec}; total {time.time()-t:.0f} s')
