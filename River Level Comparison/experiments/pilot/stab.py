# Is a quantum model more consistent between training runs, or is any smooth/periodic model? 20 seeds each.
import sys,time,numpy as np,torch
torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
out,n=sys.argv[1:3]; z=np.load(out+'/sym.npz'); S=20; t0=time.time()
lev,tr=z[n+'_lev'],z[n+'_tr']; N=len(lev); lag=lambda k:np.r_[np.full(k,np.nan),lev[:N-k]]
w=np.lib.stride_tricks.sliding_window_view(np.r_[lev,np.full(9,np.nan)],8)[1:N+1]; y=w.max(1)-lev
F=np.c_[lev,lev-lag(1),lev-lag(8),lag(8)]; ok=np.isfinite(F).all(1)&np.isfinite(y); a,b=np.flatnonzero(ok&tr),np.flatnonzero(ok&~tr)
def q(j): s=np.sort(F[a,j]); return lambda v:(np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right'))/len(s)-1
X=np.stack([q(j)(F[:,j]) for j in range(4)],1); T=np.log1p(np.maximum(y,0)*3); mu,sd=T[a].mean(),T[a].std(); T=(T-mu)/sd
rng=np.random.default_rng(1); b=rng.choice(b,min(3000,len(b)),False); Xb,Tb=torch.tensor(X[b],dtype=torch.float32),torch.tensor(T[b],dtype=torch.float32)
L=5
def circ(p,x,ent):   # p: S,L,4,3  x: S,B,4
    B=x.shape[1]; st=torch.zeros(S,B,16,dtype=torch.complex64); st[...,0]=1
    def ap(st,k,g): v=st.reshape(S,B,2**k,2,-1); return torch.einsum('sbij,sbajc->sbaic',g.expand(S,B,2,2),v).reshape(S,B,16)
    c,s=torch.cos(x*np.pi/4),torch.sin(x*np.pi/4); D=torch.stack([torch.stack([c,-s],-1),torch.stack([s,c],-1)],-2).to(torch.complex64)
    th=p/2; e=lambda t:torch.polar(torch.ones_like(t),t); C,Sn=torch.cos(th[...,1]),torch.sin(th[...,1]); A,E=th[...,0],th[...,2]
    U=torch.stack([torch.stack([C*e(-A-E),-Sn*e(A-E)],-1),torch.stack([Sn*e(E-A),C*e(A+E)],-1)],-2)
    for l in range(L):
        for k in range(4): st=ap(st,k,U[:,l,k][:,None]@D[:,:,k])
        if ent: st=st[...,PERM]
    pr=st.abs()**2; return pr@ZZ
ix=np.arange(16); bits=(ix[:,None]>>np.array([3,2,1,0]))&1
ZZ=torch.tensor(1.-2*bits,dtype=torch.float32); perm=ix.copy()
for k in range(4):
    c,t=k,(k+1)%4; perm=perm[ix^(((ix>>(3-c))&1)<<(3-t))]
PERM=torch.tensor(perm)
def make(kind):
    torch.manual_seed(3)
    if kind in('quantum','no-entangle'): return [(torch.rand(S,L,4,3)*2*np.pi).requires_grad_(),(torch.randn(S,4,1)*.5).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]
    h=11; return [(torch.randn(S,4,h)*(1.2 if kind=='sine' else .7)).requires_grad_(),((torch.rand(S,1,h)*2-1)*(np.pi if kind=='sine' else 1)).requires_grad_(),(torch.randn(S,h,1)*.3).requires_grad_(),torch.zeros(S,1,1).requires_grad_()]
def f(kind,P,x):
    if kind in('quantum','no-entangle'): return (circ(P[0],x,kind=='quantum')@P[1]+P[2])[...,0]
    u=x@P[0]+P[1]; u=torch.sin(u) if kind=='sine' else torch.nn.functional.leaky_relu(u) if kind=='relu' else torch.tanh(u); return (u@P[2]+P[3])[...,0]
for size in (300,6000):
    pool=rng.choice(a,min(size,len(a)),False); Xa,Ta=torch.tensor(X[pool],dtype=torch.float32),torch.tensor(T[pool],dtype=torch.float32)
    for kind in ('quantum','no-entangle','sine','tanh','tanh+L2','relu'):
        P=make(kind); opt=torch.optim.Adam(P,lr=.02); M=600; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,M); g=torch.Generator().manual_seed(9)
        for i in range(M):
            j=torch.randint(len(pool),(S,128),generator=g); opt.zero_grad(); l=((f(kind,P,Xa[j])-Ta[j])**2).mean(1).sum()
            if kind=='tanh+L2': l=l+3e-3*sum((p**2).sum() for p in P[::2])
            l.backward(); opt.step(); sch.step()
        with torch.no_grad():
            pred=torch.cat([f(kind,P,c.expand(S,-1,4)) for c in Xb.split(1000)],1); mse=((pred-Tb)**2).mean(1); im=[]
            for j in range(4):
                Xp=Xb.clone(); Xp[:,j]=Xp[torch.randperm(len(Xp),generator=torch.Generator().manual_seed(j)),j]
                im.append(((torch.cat([f(kind,P,c.expand(S,-1,4)) for c in Xp.split(1000)],1)-Tb)**2).mean(1)-mse)
            im=torch.stack(im,1).clamp_min(0).numpy(); sh=im/im.sum(1,keepdims=True); r2=1-mse/((Tb-Tb.mean())**2).mean()
        print('R',n,size,kind,sum(p[0].numel() for p in P),round(float(r2.mean()),4),round(float(r2.std()),4),round(float(sh.std(0).mean()),4),round(float(pred.std(0).mean()/mse.mean().sqrt()),4),flush=True)
print('T',n,round(time.time()-t0,1))
