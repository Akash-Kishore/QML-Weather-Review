"""Experiment 4, repeat on fresh rivers (RULES-1-4-FINAL.md). python -B exp4_final.py features.npz outdir workers steps [rivers|all] [settings, e.g. 0]"""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,time,traceback,numpy as np
S,Q,L=20,6,4; KINDS=('quantum','no-entangle','network')
CFG={'quantum':[(i,l) for i in('wide','near-zero') for l in(0,3e-3)],'no-entangle':[(i,l) for i in('wide','near-zero') for l in(0,3e-3)],'network':[('std',l) for l in(0,1e-3,3e-3,1e-2)]}
names=lambda f:[k[:-5] for k in np.load(f).files if k.endswith('_high')]
def ranks(X,tr): return np.stack([(np.searchsorted(np.sort(X[tr,j]),X[:,j],'left')+np.searchsorted(np.sort(X[tr,j]),X[:,j],'right'))/tr.sum()-1 for j in range(X.shape[1])],1)
def data(f,n,idx):
    Z=np.load(f); X,z,sp=[Z[f'{n}_{k}'] for k in('X','z','split')]; T=np.log1p(3*np.maximum(z-X[:,0],0)); tr=sp==0; U=ranks(X,tr)
    T=(T-T[tr].mean())/T[tr].std(); r=np.random.default_rng([4,idx]); pick=lambda g,m:(lambda i:r.choice(i,min(m,len(i)),False))(np.flatnonzero(sp==g))
    return [(U[i].astype('f4'),T[i].astype('f4')) for i in(pick(0,6000),pick(1,1500),pick(2,2500))]
def job(a):
    f_,n,idx,kind,c,steps,out=a; tag=f'{n}_{kind}_{c}'; t0=time.time()
    try:
        import torch,psutil; torch.set_num_threads(1); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); init,lam=CFG[kind][c]
        (Xa,Ta),(Xv,Tv),(Xt,Tt)=[(torch.tensor(x),torch.tensor(y)) for x,y in data(f_,n,idx)]
        ix=np.arange(64); perm=ix.copy()
        for k in range(Q): perm=perm[ix^(((ix>>(Q-1-k))&1)<<(Q-1-(k+1)%Q))]
        PERM=torch.tensor(perm); ZZ=torch.tensor(1.-2*((ix[:,None]>>np.arange(Q-1,-1,-1))&1),dtype=torch.float32); V1=torch.tensor([[1,1],[1j,-1j]],dtype=torch.complex64)/2**.5; V6=V1
        for _ in range(Q-1): V6=torch.kron(V6,V1)
        torch.manual_seed(100+idx)
        if kind=='network': h=10; P=[(torch.randn(S,Q,h)*.7).requires_grad_(),(torch.rand(S,1,h)*2-1).requires_grad_(),(torch.randn(S,h,1)*.3).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]; pen=[0,2]
        else: P=[(torch.rand(S,L,Q,3)*2*np.pi if init=='wide' else torch.randn(S,L,Q,3)*.1).requires_grad_(),(torch.randn(S,Q,1)*.4).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]; pen=[0,1]
        def f(x):
            if kind=='network': return (torch.tanh(x@P[0]+P[1])@P[2]+P[3])[...,0]
            B=x.shape[1]; th=P[0]/2; e=lambda t:torch.polar(torch.ones_like(t),t); C,N=torch.cos(th[...,1]),torch.sin(th[...,1]); A,G=th[...,0],th[...,2]
            U=torch.stack([C*e(-A-G),-N*e(A-G),N*e(G-A),C*e(A+G)],-1).reshape(S,L,Q,2,2)@V1; K=U[:,:,0]
            for q in range(1,Q): K=torch.einsum('slij,slkm->slikjm',K,U[:,:,q]).reshape(S,L,2**(q+1),2**(q+1))
            if kind=='quantum': K=K[:,:,PERM]
            ph=torch.polar(torch.ones(S,B,64),-(x*np.pi/4)@ZZ.T); st=V6[0].conj().expand(S,B,64)
            for l in range(L): st=(ph*st)@(K[:,l] if l==L-1 else V6.conj().T@K[:,l]).transpose(-1,-2)
            return ((st.abs()**2)@ZZ@P[1]+P[2])[...,0]
        opt=torch.optim.Adam(P,lr=.02); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps); g=torch.Generator().manual_seed(9)
        for i in range(steps):
            j=torch.randint(len(Xa),(S,128),generator=g); opt.zero_grad(); l=((f(Xa[j])-Ta[j])**2).mean(1).sum()+lam*sum((P[p]**2).sum() for p in pen); l.backward(); opt.step(); sch.step()
        with torch.no_grad():
            ev=lambda x:torch.cat([f(q.expand(S,-1,Q)) for q in x.split(500)],1); trn=((ev(Xa[:2000])-Ta[:2000])**2).mean(1); val=((ev(Xv)-Tv)**2).mean(1); p=ev(Xt); mse=((p-Tt)**2).mean(1); im=[]
            for j in range(Q): Xp=Xt.clone(); Xp[:,j]=Xp[torch.randperm(len(Xp),generator=torch.Generator().manual_seed(j)),j]; im.append(((ev(Xp)-Tt)**2).mean(1)-mse)
            im=torch.stack(im,1).clamp_min(0); share=im/im.sum(1,keepdim=True)
        r=dict(val=val.numpy(),train=trn.numpy(),share=share.numpy(),pred=p.numpy(),r2=(1-mse/((Tt-Tt.mean())**2).mean()).numpy(),mse=mse.numpy(),seconds=time.time()-t0)
        assert all(np.isfinite(np.asarray(v)).all() for v in r.values()) and r['pred'].shape[0]==S,'invalid number'
        np.savez(f'{out}/{tag}.tmp.npz',**r); os.replace(f'{out}/{tag}.tmp.npz',f'{out}/{tag}.npz'); return tag,None
    except Exception: return tag,traceback.format_exc()
M=['quantum','no-entangle','network','network, no penalty']; Q3=(('spread in input importance (main; lower = steadier)',0),('spread in predictions (lower = steadier)',1),('R2 (higher = better)',2))
def met(o,i): return o['share'][i].std(0).mean(),o['pred'][i].std(0).mean()/np.sqrt(o['mse'][i].mean()),o['r2'][i].mean()
def report(out,R,cs=range(4)):
    O={(n,k,c):dict(np.load(f'{out}/{n}_{k}_{c}.npz')) for n in R for k in KINDS for c in cs}; ch={(n,k):min(cs,key=lambda c:O[n,k,c]['val'].mean()) for n in R for k in KINDS}; get=lambda n,m:O[n,'network',0] if m[-1]=='y' else O[n,m,ch[n,m]]
    nr=len(R); full=np.arange(S); A=np.array([[met(get(n,m),full) for m in M] for n in R]); r=np.random.default_rng(0); need=.75*nr
    small={(n,m):{**get(n,m),'pred':get(n,m)['pred'][:,::10]} for n in R for m in M}; B=np.zeros((2000,4,3))
    for b in range(2000):
        for n in r.integers(0,nr,nr):
            for k,m in enumerate(M): B[b,k]+=np.array(met(small[R[n],m],r.integers(0,S,S)))/nr
    dr2=[A[:,0,2].mean()-A[:,k,2].mean() for k in(1,2,3)]
    for name,q in Q3:
        print('\n'+name); H=[]
        for k,m in enumerate(M):
            sg=1 if q<2 else -1; d=sg*(B[:,0,q]-B[:,k,q]); lo,hi=np.quantile(d,[.025,.975]); w=int((sg*(A[:,0,q]-A[:,k,q])<0).sum())
            if k: H.append((lo,hi,w))
            a,b_=(lo,hi) if q<2 else (-hi,-lo); print(f'{m:22s}{A[:,k,q].mean():.4f}  '+('' if k==0 else f'quantum minus this {A[:,0,q].mean()-A[:,k,q].mean():+.4f} [{a:+.4f},{b_:+.4f}] quantum better {w}/{nr}'))
        lab='HELPS' if all(h<0 and w>=need for l,h,w in H) and (q!=0 or min(dr2)>=-.01) else 'HURTS' if any(l>0 and nr-w>=need for l,h,w in H) else 'NO CLEAR DIFFERENCE'; print('label:',lab)
    print('\nhow often each setting was chosen'); [print(k,{str(CFG[k][c]):sum(ch[n,k]==c for n in R) for c in cs}) for k in KINDS]
    print('every setting: importance spread, prediction spread, R2, training error, validation error'); [print(k,CFG[k][c],np.round(np.mean([met(O[n,k,c],full)+(O[n,k,c]['train'].mean(),O[n,k,c]['val'].mean()) for n in R],0),4)) for k in KINDS for c in cs]
    print('seconds per 20-run job',{k:round(float(np.mean([O[n,k,c]['seconds'] for n in R for c in cs])),1) for k in KINDS}); print('\nby river: importance spread x4 | R2 x4'); [print(f'{n:12s}'+' '.join(f'{v:.3f}' for v in A[i,:,0])+' | '+' '.join(f'{v:.3f}' for v in A[i,:,2])) for i,n in enumerate(R)]; return A
if __name__=='__main__':
    from multiprocessing import Pool
    f,out,w,steps=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); ALL=names(f); R=ALL if len(sys.argv)<6 or sys.argv[5]=='all' else sys.argv[5].split(','); cs=range(4) if len(sys.argv)<7 else [int(c) for c in sys.argv[6].split(',')]; os.makedirs(out,exist_ok=True); t=time.time()
    J=[(f,n,ALL.index(n),k,c,steps,out) for k in KINDS for n in R for c in cs]; todo=[j for j in J if not os.path.exists(f'{out}/{j[1]}_{j[3]}_{j[4]}.npz')]
    with Pool(w) as p: bad=[r for r in p.imap_unordered(job,todo) if r[1]]
    for n,e in bad: print('FAILED',n,e)
    if bad: sys.exit(1)
    report(out,R,cs); print(f'\nall {len(J)} jobs finished, {steps} steps, total {time.time()-t:.0f} s')
