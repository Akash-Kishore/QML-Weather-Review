"""Second calculation of the experiment 3 tables from the saved files, without exp3.report. python -I -B verify_exp3.py"""
import numpy as np,glob,os
V=['none','xq3','xc3','xc4','xreal','cq3','cc3','cc4','clast8']; D={}
for f in sorted(glob.glob('new-rivers/exp3/*.npz')): n,y=os.path.basename(f)[:-4].rsplit('_',1); D.setdefault(n,{})[int(y)]=dict(np.load(f))
R=list(D); assert len(R)==40 and all(sorted(D[n])==[2021,2022,2023,2024] for n in R)
sc=lambda n,e,z:sum(d[e].sum(0) for d in D[n].values())/sum(d[z].sum() for d in D[n].values())
A=np.array([sc(n,'err','zero') for n in R]); T=np.array([sc(n,'err_top','zero_top') for n in R]); Y=np.array([[d['err'].sum(0)/d['zero'].sum() for _,d in sorted(D[n].items())] for n in R]); C=np.abs(np.diff(Y,axis=1)).mean(1); W=Y.max(1); P=np.array([np.mean([d['spread']/(d['zero'].sum()/d['n'].sum()) for d in D[n].values()],0) for n in R])
print('test hours',sum(int(d['n'].sum()) for n in R for d in D[n].values())); print('average',dict(zip(V,np.round(A.mean(0),4))))
rng=np.random.default_rng(77); bl=sorted({b for n in R for d in D[n].values() for b in d['blocks']}); ix={b:i for i,b in enumerate(bl)}; E=np.zeros((40,len(bl),9)); Z=np.zeros((40,len(bl)))
for i,n in enumerate(R):
    for d in D[n].values():
        for b,e,z in zip(d['blocks'],d['err'],d['zero']): E[i,ix[b]]+=e; Z[i,ix[b]]+=z
B=[]; reg=np.array([n[:2] for n in R]); U=np.unique(reg)
for _ in range(1500): b=rng.integers(len(bl),size=len(bl)); r=rng.integers(40,size=40); B.append((E[r][:,b].sum(1)/Z[r][:,b].sum(1)[:,None]).mean(0))
B=np.array(B); G=np.array([A[np.concatenate([np.flatnonzero(reg==u) for u in rng.choice(U,len(U))])].mean(0) for _ in range(4000)]); S=rng.integers(40,size=(4000,40))
q=lambda x:'[%+.4f,%+.4f]'%tuple(np.quantile(x,[.025,.975]))
for a,b in (('xq3','none'),('xq3','xc3'),('xq3','xc4'),('xq3','xreal'),('cq3','none'),('cq3','cc3'),('cq3','cc4'),('cq3','clast8')):
    i,j=V.index(a),V.index(b); d=A[:,i]-A[:,j]; o=[f'{a:4s}- {b:7s}{d.mean():+.4f} {q(B[:,i]-B[:,j])} better {(d<0).sum()}/40, regions {q(G[:,i]-G[:,j])}']
    for t,M in (('year-to-year',C),('worst year',W),('repeat spread',P)): e=M[:,i]-M[:,j]; o.append(f'{t} {e.mean():+.4f} {q(e[S].mean(1))}')
    print(' | '.join(o))
print('worst year average',dict(zip(V,np.round(W.mean(0),4)))); print('by test year',{y:dict(zip(V,np.round(Y[:,k].mean(0),3))) for k,y in enumerate(range(2021,2025))})
