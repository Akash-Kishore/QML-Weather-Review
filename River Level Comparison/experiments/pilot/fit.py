# HMM vs quantum memory (hidden quantum Markov model) at a given memory dimension
import sys,time,numpy as np,torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
out,kind,d,w,steps=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); LR=float(sys.argv[6])
z=np.load(out+'/sym.npz'); R=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']
X,L,BURN,SEEDS,BS=4,96,24,4,48
M=len(R)*SEEDS; riv=np.repeat(np.arange(len(R)),SEEDS); t0=time.time(); torch.manual_seed(5); rng=np.random.default_rng(5)
def starts(n,tr,stride):
    s=z[n+'_s']; k=(s>=0)&(z[n+'_tr']==tr); c=np.r_[0,np.cumsum(k)]; i=np.arange(0,len(s)-L+1,stride); return i[(c[i+L]-c[i])==L]
trs=[starts(n,True,1) for n in R]; tes=[starts(n,False,L-BURN) for n in R]; seq=[z[n+'_s'] for n in R]
if kind=='hmm': P=[torch.randn(M,d,X*d).mul(.5).requires_grad_()]
else: P=[torch.randn(M,X*w*d,d,2).requires_grad_()]
def model():
    if kind=='hmm': return P[0].softmax(-1).reshape(M,d,X,d).transpose(1,2)
    Q,_=torch.linalg.qr(torch.view_as_complex(P[0])); return Q.reshape(M,X,w,d,d)
def nll(K,x):   # x: M,B,L -> per-window mean bits after burn-in
    B=x.shape[1]; mi=torch.arange(M)[:,None].expand(M,B); tot=0
    b=torch.full((M,B,1,d),1./d) if kind=='hmm' else (torch.eye(d,dtype=torch.complex128)/d).expand(M,B,d,d)
    for t in range(L):
        A=K[mi,x[:,:,t]]
        if kind=='hmm': b=b@A; p=b.sum((-1,-2))
        else:
            b=(A@b[:,:,None]@A.mH).sum(2); p=b.diagonal(dim1=-2,dim2=-1).sum(-1).real
        p=p.clamp_min(1e-12); b=b/p[...,None,None]
        if t>=BURN: tot=tot-p.log2()
    return tot/(L-BURN)
opt=torch.optim.Adam(P,lr=LR); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=LR/20)
idx=np.arange(L)
def batch(sets,n):
    return torch.tensor(np.stack([seq[r][rng.choice(sets[r],n)[:,None]+idx] for r in riv]))
for i in range(steps):
    opt.zero_grad(); l=nll(model(),batch(trs,BS)); l.mean(1).sum().backward(); opt.step(); sch.step()
with torch.no_grad():
    K=model(); g=np.random.default_rng(0)
    tr=torch.cat([nll(K,torch.tensor(np.stack([seq[r][trs[r][(np.arange(100)*7919+j*31)%len(trs[r])][:,None]+idx] for r in riv]))) for j in range(4)],1).mean(1).numpy()
    m=max(map(len,tes)); te=np.full((M,m),np.nan)
    for a in range(0,m,100):
        ii=np.stack([tes[r][np.arange(a,min(a+100,m))%len(tes[r])] for r in riv]); v=nll(K,torch.tensor(np.stack([seq[r][ii[k][:,None]+idx] for k,r in enumerate(riv)]))).numpy()
        for k,r in enumerate(riv): n=max(0,min(len(tes[r])-a,v.shape[1])); te[k,a:a+n]=v[k,:n]
np.savez(f'{out}/fit_{kind}_{d}_{w}_{LR}.npz',K=K.numpy(),train=tr,test=te,riv=riv)
print(kind,d,w,LR,'train',np.round(tr.reshape(len(R),SEEDS).min(1),4),'test(best train seed)',np.round([np.nanmean(te[r*SEEDS+tr.reshape(len(R),SEEDS)[r].argmin()]) for r in range(len(R))],4),round(time.time()-t0,1),'s')
