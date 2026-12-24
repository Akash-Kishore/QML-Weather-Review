"""Separate tables for the averages over all 20 starts (experiment 6) and the row with 1,000 measurements (experiment 1), from the saved scores of each window and draw. The models are not scored again here. python -B verify_averages.py"""
import glob,os,numpy as np
g=np.random.default_rng(4242); N=['quantum 2','quantum 3','quantum 4','classical 2','classical 3','classical 4','classical 5']
R=sorted({os.path.basename(f).split('_')[0] for f in glob.glob('repeat/original/*.npz')}); assert len(R)==40
V=[];B=[]
for r in R:
    z=[np.load(f'repeat/original/{r}_{k}.npz') for k in range(7)]; assert all((q['blocks']==z[0]['blocks']).all() for q in z); V.append(np.stack([q['mean'] for q in z],1)); B.append(z[0]['blocks'])
u=np.unique(np.concatenate(B)); S=np.zeros((40,len(u),7)); C=np.zeros((40,len(u)))
for i in range(40): j=np.searchsorted(u,B[i]); S[i,j]=V[i]; C[i,j]=1
M=np.array([v.mean(0) for v in V]); D=[]
for _ in range(3000): w=np.bincount(g.integers(0,len(u),len(u)),minlength=len(u)); r=g.integers(0,40,40); D.append(np.mean(np.einsum('b,rbk->rk',w,S[r])/(C[r]@w)[:,None],0))
D=np.array(D)
for a,b in ((0,3),(1,4),(2,5),(0,4),(1,5),(2,6)):
    d=M[:,a]-M[:,b]; lo,hi=np.percentile(D[:,a]-D[:,b],[2.5,97.5]); w=int((d<0).sum()); print(f'experiment 6, mean of 20 starts: {N[a]} - {N[b]} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {w}/40','HELPS' if hi<0 and w>=30 else 'HURTS' if lo>0 and 40-w>=30 else 'NO CLEAR DIFFERENCE')
Z=[np.load(f'fresh-rivers/exp1/{r}_100.npz') for r in R]; A=np.array([z['ap'].mean(0) for z in Z]); Q=np.array([z['boot'] for z in Z]); d=A[:,0]-A[:,7]; m=[np.nanmean((Q[:,b,0]-Q[:,b,7])[g.integers(0,40,40)]) for b in range(Q.shape[1])]
print(f'experiment 1, exact quantum kernel - 1,000 measurements {d.mean():+.4f} [{np.percentile(m,2.5):+.4f}, {np.percentile(m,97.5):+.4f}] {int((d>0).sum())}/40')
