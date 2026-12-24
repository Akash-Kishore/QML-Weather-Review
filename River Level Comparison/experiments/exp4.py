import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
D=sys.argv[1]; STEPS=int(sys.argv[2]); W=int(sys.argv[3]); R=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']; S=20; Q=6; L=4
CFG={'quantum':[(i,l) for i in('wide','near-zero') for l in(0,3e-3)],'no-entangle':[(i,l) for i in('wide','near-zero') for l in(0,3e-3)],'network':[('std',l) for l in(0,1e-3,3e-3,1e-2)]}
def data(n):
    Z=np.load(D+'/rivers.npz'); X,z,sp=[Z[f'{n}_{k}'] for k in('X','z','split')]; T=np.log1p(3*np.maximum(z-X[:,0],0)); tr=sp==0
    U=np.stack([(np.searchsorted(np.sort(X[tr,j]),X[:,j],'left')+np.searchsorted(np.sort(X[tr,j]),X[:,j],'right'))/tr.sum()-1 for j in range(6)],1)
    T=(T-T[tr].mean())/T[tr].std(); r=np.random.default_rng([4,R.index(n)]); pick=lambda g,m:(lambda i:r.choice(i,min(m,len(i)),False))(np.flatnonzero(sp==g))
    return [(U[i].astype('f4'),T[i].astype('f4')) for i in(pick(0,6000),pick(1,1500),pick(2,2500))]
def job(a):
    import torch; torch.set_num_threads(1); n,kind,c=a; init,lam=CFG[kind][c]; t0=time.time()
    (Xa,Ta),(Xv,Tv),(Xt,Tt)=[(torch.tensor(x),torch.tensor(y)) for x,y in data(n)]
    ix=np.arange(64); perm=ix.copy()
    for k in range(Q): perm=perm[ix^(((ix>>(Q-1-k))&1)<<(Q-1-(k+1)%Q))]
    PERM=torch.tensor(perm); ZZ=torch.tensor(1.-2*((ix[:,None]>>np.arange(Q-1,-1,-1))&1),dtype=torch.float32); V1=torch.tensor([[1,1],[1j,-1j]],dtype=torch.complex64)/2**.5; V6=V1
    for _ in range(Q-1): V6=torch.kron(V6,V1)
    torch.manual_seed(100+R.index(n))
    if kind=='network': h=10; P=[(torch.randn(S,Q,h)*.7).requires_grad_(),(torch.rand(S,1,h)*2-1).requires_grad_(),(torch.randn(S,h,1)*.3).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]; pen=[0,2]
    else: P=[(torch.rand(S,L,Q,3)*2*np.pi if init=='wide' else torch.randn(S,L,Q,3)*.1).requires_grad_(),(torch.randn(S,Q,1)*.4).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]; pen=[0,1]
    def f(x):
        if kind=='network': return (torch.tanh(x@P[0]+P[1])@P[2]+P[3])[...,0]
        B=x.shape[1]; th=P[0]/2; e=lambda t:torch.polar(torch.ones_like(t),t); C,N=torch.cos(th[...,1]),torch.sin(th[...,1]); A,G=th[...,0],th[...,2]
        U=torch.stack([C*e(-A-G),-N*e(A-G),N*e(G-A),C*e(A+G)],-1).reshape(S,L,Q,2,2)@V1; K=U[:,:,0]
        for q in range(1,Q): K=torch.einsum('slij,slkm->slikjm',K,U[:,:,q]).reshape(S,L,2**(q+1),2**(q+1))
        if kind=='quantum': K=K[:,:,PERM]
        ph=torch.polar(torch.ones(S,B,64),-(x*np.pi/4)@ZZ.T); st=V6[0].conj().expand(S,B,64)   # data rotations are diagonal in this basis
        for l in range(L): st=(ph*st)@(K[:,l] if l==L-1 else V6.conj().T@K[:,l]).transpose(-1,-2)
        return ((st.abs()**2)@ZZ@P[1]+P[2])[...,0]
    opt=torch.optim.Adam(P,lr=.02); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS); g=torch.Generator().manual_seed(9)
    for i in range(STEPS):
        j=torch.randint(len(Xa),(S,128),generator=g); opt.zero_grad(); l=((f(Xa[j])-Ta[j])**2).mean(1).sum()+lam*sum((P[p]**2).sum() for p in pen); l.backward(); opt.step(); sch.step()
    with torch.no_grad():
        ev=lambda x:torch.cat([f(q.expand(S,-1,Q)) for q in x.split(500)],1); val=float(((ev(Xv)-Tv)**2).mean()); p=ev(Xt); mse=((p-Tt)**2).mean(1); im=[]
        for j in range(Q):
            Xp=Xt.clone(); Xp[:,j]=Xp[torch.randperm(len(Xp),generator=torch.Generator().manual_seed(j)),j]; im.append(((ev(Xp)-Tt)**2).mean(1)-mse)
        im=torch.stack(im,1).clamp_min(0); sh=(im/im.sum(1,keepdim=True)).numpy()
    return n,kind,c,val,sh,p.numpy(),(1-mse/((Tt-Tt.mean())**2).mean()).numpy(),mse.numpy(),time.time()-t0
if __name__=='__main__':
    t0=time.time(); J=[(n,k,c) for k in('quantum','no-entangle','network') for n in R for c in range(4)]
    if len(sys.argv)>4: J=[J[0],J[32],J[64]]
    with ProcessPoolExecutor(W) as ex: O={(a[0],a[1],a[2]):a[3:] for a in ex.map(job,J)}
    if len(sys.argv)>4: print({k:(round(v[0],3),round(float(v[3].mean()),3),round(v[5],1)) for k,v in O.items()}); sys.exit()
    ch={(n,k):min(range(4),key=lambda c:O[n,k,c][0]) for n in R for k in CFG}; M=['quantum','no-entangle','network','network, no penalty']; get=lambda n,m:O[n,'network',0] if m[-1]=='y' else O[n,m,ch[n,m]]
    met=lambda o,i:(o[1][i].std(0).mean(),o[2][i].std(0).mean()/np.sqrt(o[4][i].mean()),o[3][i].mean()); full=np.arange(S); A=np.array([[met(get(n,m),full) for m in M] for n in R])
    r=np.random.default_rng(0); B=np.zeros((2000,4,3)); cache={}
    small={(n,m):(lambda o:(None,o[1],o[2][:,::10],o[3],o[4]))(get(n,m)) for n in R for m in M}
    for b in range(2000):
        for n in r.integers(0,8,8):
            for k,m in enumerate(M): B[b,k]+=np.array(met(small[R[n],m],r.integers(0,S,S)))/8
    for q,name in enumerate(('spread in input importance (lower = steadier)','spread in predictions (lower = steadier)','R2 (higher = better)')):
        print('\n'+name)
        for k,m in enumerate(M):
            d=np.quantile(B[:,0,q]-B[:,k,q],[.025,.975]); w=(A[:,0,q]<A[:,k,q]).sum() if q<2 else (A[:,0,q]>A[:,k,q]).sum(); print(f'{m:22s}{A[:,k,q].mean():.4f}  '+('' if k==0 else f'quantum minus this {A[:,0,q].mean()-A[:,k,q].mean():+.4f} [{d[0]:+.4f},{d[1]:+.4f}] quantum better {w}/8')+'   '+' '.join(f'{v:.3f}' for v in A[:,k,q]))
    print('\nchosen settings'); [print(k,[CFG[k][ch[n,k]] for n in R]) for k in CFG]
    print('every setting: importance spread, prediction spread, R2'); [print(k,CFG[k][c],np.round(np.mean([met(O[n,k,c],full) for n in R],0),4)) for k in CFG for c in range(4)]
    print('seconds per 20-run job',{k:round(np.mean([O[n,k,c][5] for n in R for c in range(4)]),1) for k in CFG}); np.savez(D+'/exp4.npz',table=A,boot=B,models=M,rivers=R); print('total',round(time.time()-t0),'s')
