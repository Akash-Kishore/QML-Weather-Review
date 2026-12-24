# Does a compact memory state improve a retrained classical forecaster? Held-out years, 24 h peak rise.
import sys,glob,re,numpy as np
from concurrent.futures import ProcessPoolExecutor
out=sys.argv[1]; z=np.load(out+'/sym.npz'); R=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']; SEEDS=4
def best():
    B={}
    for f in [q for q in glob.glob(out+'/fit_*.npz') if q.count('_')>q.rsplit('fit_',1)[0].count('_')+3]:
        k,d,w,lr=re.search(r'fit_(h?q?mm)_(\d+)_(\d+)_([\d.]+)\.npz',f).groups(); g=np.load(f)
        for r in range(8):
            i=r*SEEDS+g['train'][r*SEEDS:(r+1)*SEEDS].argmin(); key=(k+d,r)
            if key not in B or g['train'][i]<B[key][0]: B[key]=(g['train'][i],np.nanmean(g['test'][i]),g['K'][i],k)
    return B
def belief(K,k,s):
    d=K.shape[-1]; F=np.full((len(s),d if k=='hmm' else d*d),np.nan); b=None
    iu=np.triu_indices(d,1)
    for t,x in enumerate(s):
        if x<0: b=None; continue
        if b is None: b=np.full((1,d),1/d) if k=='hmm' else np.eye(d,dtype=complex)/d
        b=b@K[x] if k=='hmm' else sum(A@b@A.conj().T for A in K[x]); b=b/(b.sum() if k=='hmm' else np.trace(b).real)
        F[t]=b[0] if k=='hmm' else np.r_[np.diag(b).real,b[iu].real,b[iu].imag]
    return F
def river(a):
    r,B=a; n=R[r]
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    lev,s,tr,tt=z[n+'_lev'],z[n+'_s'],z[n+'_tr'],z[n+'_t']; N=len(s); c=np.r_[np.nan,np.diff(lev)]
    w=np.lib.stride_tricks.sliding_window_view(np.r_[lev,np.full(9,np.nan)],8)[1:N+1]; y=w.max(1)-lev
    day=(tt%8766)/8766*2*np.pi; F0=np.c_[lev,c,np.sin(day),np.cos(day)]
    H=np.stack([np.r_[np.full(j,np.nan),c[:N-j]] for j in range(1,24)],1); mx=np.stack([np.r_[np.full(j,np.nan),lev[:N-j]]-lev for j in (2,4,8,16,23)],1)
    full=np.c_[F0,H,mx]; ok=np.isfinite(full).all(1)&np.isfinite(y); a,b=ok&tr,ok&~tr; res={}
    def fit(X): return np.mean([np.abs(G(loss='absolute_error',max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=1,early_stopping=False,random_state=q).fit(X[a],y[a]).predict(X[b])-y[b]).mean() for q in (1,)])
    res['persist']=np.abs(y[b]).mean(); res['now only']=fit(F0); res['full 72 h']=fit(full)
    for (k,rr),v in B.items():
        if rr!=r: continue
        q=belief(v[2],v[3],s); q=np.nan_to_num(q); res['now+'+k]=fit(np.c_[F0,q]); 
        if k in('hqmm2','hqmm3','hmm4','hmm9'): res['full+'+k]=fit(np.c_[full,q])
    return n,int(b.sum()),res
if __name__=='__main__':
    B=best(); K=sorted({k for k,_ in B},key=lambda k:(k.startswith('hq'),int(re.sub(r'\D','',k))))
    print('held-out bits per step'); print('%-8s'%'model',*['%8s'%n[:8] for n in R],'    mean')
    for k in K: v=[B[(k,r)][1] for r in range(8)]; print('%-8s'%k,*['%8.4f'%x for x in v],'%8.4f'%np.mean(v))
    print('train'); 
    for k in K: v=[B[(k,r)][0] for r in range(8)]; print('%-8s'%k,*['%8.4f'%x for x in v],'%8.4f'%np.mean(v))
    with ProcessPoolExecutor(8) as ex: out_=list(ex.map(river,[(r,B) for r in range(8)]))
    names=list(out_[0][2]); print('\n24 h peak-rise error as % of persistence (lower is better)'); 
    for m in names: v=[100*o[2][m]/o[2]['persist'] for o in out_]; print('%-12s'%m,*['%7.1f'%x for x in v],'%7.2f'%np.mean(v))
