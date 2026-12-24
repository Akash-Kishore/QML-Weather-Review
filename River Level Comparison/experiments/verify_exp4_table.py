"""Separate recomputation of the experiment 4 table from the saved predictions. NumPy only. python -B verify_exp4_table.py features.npz exp4dir"""
import sys,os,numpy as np,time
f,d=sys.argv[1:3]; F=np.load(f); R=[k[:-5] for k in F.files if k.endswith('_high')]; t0=time.time(); KIND=('quantum','no-entangle','network'); miss=[(n,k,c) for n in R for k in KIND for c in range(4) if not os.path.exists(f'{d}/{n}_{k}_{c}.npz')]; print('missing parts',len(miss),'extra files',len(os.listdir(d))-480); assert not miss
run={}; bad=0; r2gap=0
for i,n in enumerate(R):
    X,z,sp=[F[f'{n}_{k}'] for k in('X','z','split')]; T=np.log(1+3*np.clip(z-X[:,0],0,None)); a=sp==0; T=((T-T[a].mean())/T[a].std()); g=np.random.default_rng([4,i])
    for s,m in((0,6000),(1,1500),(2,2500)): ix=np.flatnonzero(sp==s); ix=g.choice(ix,min(m,len(ix)),False)
    y=T[ix].astype('f4').astype(float)
    for k in KIND:
        for c in range(4):
            o=np.load(f'{d}/{n}_{k}_{c}.npz'); bad+=sum(not np.isfinite(o[q]).all() for q in o.files); p=o['pred'].astype(float); assert p.shape==(20,len(y)) and o['share'].shape==(20,6); assert np.allclose(o['share'].sum(1),1,atol=1e-4) and len(np.unique(p[:,0]))==20
            mse=((p-y)**2).mean(1); r2=1-mse/y.var(); r2gap=max(r2gap,np.abs(r2-o['r2']).max()); run[n,k,c]=dict(share=o['share'].astype(float),pred=p,mse=mse,r2=r2,val=o['val'].astype(float))
print('invalid arrays',bad,'; accuracy recomputed from saved predictions, largest difference',f'{r2gap:.1e}'); C={(n,k):int(np.argmin([run[n,k,c]['val'].mean() for c in range(4)])) for n in R for k in KIND}
M=('quantum','no-entangle','network tuned','network plain'); pick=lambda n,m:run[n,'network',0] if m==3 else run[n,KIND[m],C[n,KIND[m]]]
def stats(o,j,sub=1): s=o['share'][j]; p=o['pred'][j][:,::sub]; return [np.sqrt(((s-s.mean(0))**2).mean(0)).mean(),np.sqrt(((p-p.mean(0))**2).mean(0)).mean()/o['mse'][j].mean()**.5,o['r2'][j].mean()]
A=np.array([[stats(pick(n,m),np.arange(20)) for m in range(4)] for n in R]); print('averages (importance spread, prediction spread, R2)'); [print(f'  {M[m]:14s}',A[:,m].mean(0).round(4)) for m in range(4)]
g=np.random.default_rng(77); B=np.empty((40,4,400,3))
for i,n in enumerate(R):
    for m in range(4):
        for b in range(400): B[i,m,b]=stats(pick(n,m),g.integers(0,20,20),10)
Z=np.empty((4000,4,3))
for b in range(4000): i=g.integers(0,40,40); Z[b]=np.stack([B[i,m,g.integers(0,400,40)].mean(0) for m in range(4)])
for q,(name,sg) in enumerate((('importance spread',1),('prediction spread',1),('R2',-1))):
    H=[]; print(name)
    for m in(1,2,3): D=Z[:,0,q]-Z[:,m,q]; lo,hi=np.percentile(D,[2.5,97.5]); w=int((sg*(A[:,0,q]-A[:,m,q])<0).sum()); H.append((lo,hi,w) if sg>0 else (-hi,-lo,w)); print(f'   quantum minus {M[m]:14s}{(A[:,0,q]-A[:,m,q]).mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/40')
    ok=q>0 or min(A[:,0,2].mean()-A[:,m,2].mean() for m in(1,2,3))>=-.01; print('   label:','helps' if ok and all(h<0 and w>=30 for l,h,w in H) else 'hurts' if any(l>0 and 40-w>=30 for l,h,w in H) else 'no clear difference')
print(f'{time.time()-t0:.0f} s')
