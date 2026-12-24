"""Second calculation of the experiment 2 result, not using exp2.report or series.boot. python -B verify_exp2.py"""
import os,sys; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, glob
F=sorted(glob.glob('new-rivers/exp2/*.npz')); R=[np.load(f) for f in F]; N=['q2','q3','q4','c2','c3','c4','c5']; assert len(F)==40
A={k:[r['best'][:,i] for r in R] for i,k in enumerate(N)}; A['chain']=[r['chain'] for r in R]; A['bestq']=[r['best'][:,int(np.argmin([r['val'][i].min() for i in range(3)]))] for r in R]; S={k:[r['mean'][:,i] for r in R] for i,k in enumerate(N)}
rng=np.random.default_rng(99); pre=np.array([os.path.basename(f)[:2] for f in F])
def compare(a,b,src):
    D=[x-y for x,y in zip(src[a],src[b])]; m=np.array([d.mean() for d in D]); blocks=[dict(zip(r['blocks'],d)) for r,d in zip(R,D)]; allb=sorted(set().union(*blocks)); G=np.array([[q.get(b,np.nan) for b in allb] for q in blocks]); o=[]
    for _ in range(1000):
        with np.errstate(all='ignore'): o.append(np.nanmean(G[rng.integers(40,size=40)][:,rng.integers(len(allb),size=len(allb))],1).mean())
    # regions resampled whole, in case neighbouring rivers behave alike
    U=np.unique(pre); reg=[np.concatenate([m[pre==u] for u in rng.choice(U,len(U))]).mean() for _ in range(4000)]
    return m.mean(),*np.quantile(o,[.025,.975]),int((m<0).sum()),*np.quantile(reg,[.025,.975]),(m/np.array([x.mean() for x in src[b]])).mean()*100
for a,b in (('q2','c2'),('q3','c3'),('q4','c4'),('q2','c3'),('q3','c4'),('q4','c5'),('bestq','chain'),('c5','chain')):
    v=compare(a,b,A); w=compare(a,b,S) if a in N and b in N else None
    print(f'{a:6s}- {b:6s}{v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}] better {v[3]}/40 | regions resampled [{v[4]:+.4f},{v[5]:+.4f}] | {v[6]:+.1f}%'+(f' || average over 20 starts {w[0]:+.4f} [{w[1]:+.4f},{w[2]:+.4f}] {w[3]}/40' if w else ''))
