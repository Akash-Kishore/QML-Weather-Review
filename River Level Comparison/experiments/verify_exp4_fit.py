"""Independent check of experiment 4 training: circuits applied gate by gate in double precision, hand-written Adam, own importance code.
python -B verify_exp4_fit.py features.npz tmpdir [short steps]. Torch only; the table check is a separate program."""
import os; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import sys,time,math,numpy as np,torch,exp4_final as E; torch.set_num_threads(1); from scipy.stats import rankdata
def ry(p,a,q): sh=p.movedim(q+2,-1); c,s=torch.cos(a/2),torch.sin(a/2); x,y=sh[...,0],sh[...,1]; k=a.dim(); e=[...]+[None]*(x.dim()-k); c,s=c[tuple(e)],s[tuple(e)]; return torch.stack([c*x-s*y,s*x+c*y],-1).movedim(-1,q+2)
def rz(p,a,q): sh=p.movedim(q+2,-1); e=tuple([...]+[None]*(sh.dim()-1-a.dim())); return torch.stack([sh[...,0]*torch.exp(-.5j*a)[e],sh[...,1]*torch.exp(.5j*a)[e]],-1).movedim(-1,q+2)
def cx(p,c,t): m=p.movedim((c+2,t+2),(-2,-1)); return torch.stack([m[...,0,:],m[...,1,:].flip(-1)],-2).movedim((-2,-1),(c+2,t+2))
def model(kind,P,x):
    if kind=='network': return sum(P[2][:,None,h,0]*torch.tanh((x*P[0][:,None,:,h]).sum(-1)+P[1][:,:,h]) for h in range(10))+P[3][:,:,0]
    S,B=x.shape[:2]; p=torch.zeros((S,B)+(2,)*6,dtype=torch.complex128); p[(slice(None),slice(None))+(0,)*6]=1
    for l in range(4):
        for q in range(6): p=ry(p,x[:,:,q]*math.pi/2,q)
        for q in range(6): p=rz(ry(rz(p,P[0][:,l,q,0:1].expand(S,B),q),P[0][:,l,q,1:2].expand(S,B),q),P[0][:,l,q,2:3].expand(S,B),q)
        if kind=='quantum':
            for q in range(6): p=cx(p,q,(q+1)%6)
    pr=p.abs()**2; out=P[2][:,:,0].expand(S,B)
    for q in range(6): m=pr.movedim(q+2,-1).flatten(2,-2).sum(2); out=out+P[1][:,q]*(m[...,0]-m[...,1])
    return out
def mine(f,n,idx,kind,c,steps):
    F=np.load(f); X,z,sp=[F[f'{n}_{k}'] for k in('X','z','split')]; T=np.log(1+3*np.clip(z-X[:,0],0,None)); a=sp==0; T=(T-T[a].mean())/T[a].std(); U=np.stack([np.searchsorted(np.sort(X[a,j]),X[:,j],'left')/a.sum()+np.searchsorted(np.sort(X[a,j]),X[:,j],'right')/a.sum()-1 for j in range(6)],1)
    assert np.allclose(U[a,0],2*(rankdata(X[a,0])-.5)/a.sum()-1); r=np.random.default_rng([4,idx]); D=[]
    for g,m in((0,6000),(1,1500),(2,2500)): i=np.flatnonzero(sp==g); i=r.choice(i,min(m,len(i)),False); D.append((torch.tensor(U[i].astype('f4')).double(),torch.tensor(T[i].astype('f4')).double()))
    (Xa,Ta),(Xv,Tv),(Xt,Tt)=D; init,lam=E.CFG[kind][c]; torch.manual_seed(100+idx); S=20
    if kind=='network': P=[torch.randn(S,6,10)*.7,torch.rand(S,1,10)*2-1,torch.randn(S,10,1)*.3,torch.zeros(S,1,1)]; pen=(0,2)
    else: P=[torch.rand(S,4,6,3)*2*np.pi if init=='wide' else torch.randn(S,4,6,3)*.1,torch.randn(S,6,1)*.4,torch.zeros(S,1,1)]; pen=(0,1)
    P=[p.double().requires_grad_() for p in P]; m=[torch.zeros_like(p) for p in P]; v=[torch.zeros_like(p) for p in P]; g=torch.Generator().manual_seed(9)
    for i in range(steps):
        j=torch.randint(len(Xa),(S,128),generator=g); loss=((model(kind,P,Xa[j])-Ta[j])**2).mean(1).sum()+lam*sum((P[k]**2).sum() for k in pen); G=torch.autograd.grad(loss,P); lr=.02*(1+math.cos(math.pi*i/steps))/2
        with torch.no_grad():
            for p,q,a_,b in zip(P,G,m,v): a_.mul_(.9).add_(.1*q); b.mul_(.999).add_(.001*q*q); p-=lr*(a_/(1-.9**(i+1)))/((b/(1-.999**(i+1))).sqrt()+1e-8)
    with torch.no_grad():
        ev=lambda x:torch.cat([model(kind,P,x[i:i+500].expand(S,-1,6)) for i in range(0,len(x),500)],1); p=ev(Xt); mse=((p-Tt)**2).mean(1); im=[]
        for j in range(6): Y=Xt.clone(); Y[:,j]=Xt[torch.randperm(len(Xt),generator=torch.Generator().manual_seed(j)),j]; im.append((((ev(Y)-Tt)**2).mean(1)-mse).clamp(min=0))
        im=torch.stack(im,1); return dict(pred=p.numpy(),share=(im/im.sum(1,keepdim=True)).numpy(),r2=(1-mse/Tt.var(unbiased=False)).numpy(),val=((ev(Xv)-Tv)**2).mean(1).numpy())
if __name__=='__main__':
    f,tmp=sys.argv[1:3]; steps=int(sys.argv[3]) if len(sys.argv)>3 else 60; os.makedirs(tmp,exist_ok=True); R=E.names(f); t0=time.time()
    for idx,kind,c in((5,'quantum',1),(22,'quantum',2),(5,'no-entangle',0),(30,'no-entangle',3),(11,'network',0),(38,'network',2)):
        n=R[idx]; tag,err=E.job((f,n,idx,kind,c,steps,tmp)); assert err is None,err; a=np.load(f'{tmp}/{tag}.npz'); b=mine(f,n,idx,kind,c,steps); print(f'{n} {kind} setting {c}, {steps} steps: largest difference',{k:f'{np.abs(a[k]-b[k]).max():.1e}' for k in b},f'{time.time()-t0:.0f} s',flush=True); assert np.abs(a['pred']-b['pred']).max()<5e-3 and np.abs(a['share']-b['share']).max()<5e-3
