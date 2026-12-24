"""Separate recomputation for experiment 5. Uses only the operators K and T and the river symbols; own filter, own sampling, own ranges. python -B verify_exp5_table.py fitdir outdir"""
import sys,os,glob,time,numpy as np; fd,od=sys.argv[1:3]; t0=time.time(); R=sorted(os.path.basename(f)[:-4] for f in glob.glob(od+'/*.npz')); O={n:np.load(f'{od}/{n}.npz') for n in R}; print(len(R),'rivers'); g=np.random.default_rng(99)
def filt(step,read,s0,x,score):                       # many windows at once; step(state,symbols)->unnormalised, read(state)->weight
    s=np.repeat(s0[None],len(x),0); b=np.zeros(len(x)); lo=x.shape[1]-score
    for t in range(x.shape[1]): s=step(s,x[:,t]); w=read(s); s=s/w.reshape(-1,*[1]*(s.ndim-1)); b-=np.log2(w)*(t>=lo)
    return b/score
gap=0; gaps=0
for n in R[::4]:
    for q in(2,3,4):
        z=np.load(f'{fd}/{n}_{q-2}.npz'); K,x=z['K'],z['te'].astype(int); assert np.abs(np.einsum('xba,xbc->ac',K.conj(),K)-np.eye(q)).max()<1e-9
        b=filt(lambda s,y:np.einsum('wab,wbc,wdc->wad',K[y],s,K[y].conj()),lambda s:np.einsum('waa->w',s).real,np.eye(q,dtype=complex)/q,x,72); gap=max(gap,np.abs(b-O[n][f'full quantum {q}']).max())
    for c,i in((2,3),(3,4),(4,5),(5,6),(9,7),(16,8)):
        z=np.load(f'{fd}/{n}_{i}.npz'); T,x=z['T'],z['te'].astype(int); assert np.abs(T.sum((0,2))-1).max()<1e-9 and T.min()>=0; b=filt(lambda s,y:np.einsum('wi,wij->wj',s,T[y]),lambda s:s.sum(1),np.full(c,1/c),x,72); gap=max(gap,np.abs(b-O[n][f'full classical {c}']).max())
print('exact scores rebuilt from the operators, largest difference',f'{gap:.1e}'); assert gap<1e-9
new={r:[] for r in(100,1000,10000,1000000)}; old={r:[] for r in new}                # runs: fresh random draws at the saved choice of history length and weight, 2 states, no error
for n in R:
    z=np.load(f'{fd}/{n}_0.npz'); K,x,share=z['K'],z['te'].astype(int),z['share']; W=len(x)
    for r in new:
        h,a=O[n][f'info 2 no error {r}'][:2]; h=int(h); idx=np.arange(24,96); H=np.stack([x[:,idx-h+k] for k in range(h)],-1).reshape(-1,h) if h else np.zeros((W*72,0),int); y=x[:,24:].ravel(); s=np.repeat(np.eye(2,dtype=complex)[None]/2,len(y),0)
        for k in range(h): s=np.einsum('wab,wbc,wdc->wad',K[H[:,k]],s,K[H[:,k]].conj())
        joint=np.einsum('xab,wbc,xac->wx',K,s,K.conj()).real.clip(0); alls=np.c_[joint,(1-joint.sum(1)).clip(0)]; c=g.multinomial(r,alls/alls.sum(1,keepdims=True)); hit=c[np.arange(len(y)),y]; kept=c[:,:4].sum(1); new[r].append(-np.log2((hit+a*share[y])/(kept+a)).mean()); old[r].append(O[n][f'runs 2 no error {r}'].mean())
for r in new: d=np.array(new[r])-np.array(old[r]); print(f'{r:>9,d} runs, new random draws: mean {np.mean(new[r]):.4f}, saved {np.mean(old[r]):.4f}, largest river difference {np.abs(d).max():.4f}')
pairs=[(f'full quantum {q}',f'full classical {c}') for q,c in((2,4),(3,9),(4,16))]+[(f'noise {q} {s}',f'full classical {q}') for q in(2,3,4) for s in('no error','e=0.0003','e=0.001','e=0.003','e=0.01','e=0.03','ion trap','superconducting good','superconducting poor')]+[(f'runs {q} {s} {10**k}',f'full classical {q}') for q in(2,3,4) for s in('no error','ion trap','superconducting good') for k in range(2,8)]
need=sorted({k for p in pairs for k in p}); V={n:np.stack([O[n][k] for k in need],1) for n in R}; bl={n:O[n]['blocks'] for n in R}; u=np.unique(np.concatenate(list(bl.values()))); S=np.zeros((len(R),len(u),len(need))); N=np.zeros((len(R),len(u)))
for i,n in enumerate(R): j=np.searchsorted(u,bl[n]); S[i,j]=V[n]; N[i,j]=1
M=S.sum(1)/N.sum(1)[:,None]; B=[]
for _ in range(3000): c=np.bincount(g.integers(0,len(u),len(u)),minlength=len(u)); r=g.integers(0,len(R),len(R)); m=np.einsum('b,rbk->rk',c,S)/np.maximum((N*c).sum(1),1e-9)[:,None]; m[(N*c).sum(1)==0]=np.nan; B.append(np.nanmean(m[r],0))
B=np.array(B); lab={}
for a,b in pairs:
    i,j=need.index(a),need.index(b); d=M[:,i]-M[:,j]; lo,hi=np.percentile(B[:,i]-B[:,j],[2.5,97.5]); w=(d<0).sum(); lab[a]='HELPS' if hi<0 and w>=.75*len(R) else 'HURTS' if lo>0 and len(R)-w>=.75*len(R) else 'NO CLEAR DIFFERENCE'; print(f'{a:36s}{M[:,i].mean():.4f} {M[:,j].mean():.4f} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {w}/{len(R)} {lab[a]}')
print(f'{time.time()-t0:.0f} s')
