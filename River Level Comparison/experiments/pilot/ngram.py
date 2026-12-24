# Simple Markov-chain references on the same held-out symbols, plus renewal-process memory
import sys,numpy as np
out=sys.argv[1]; z=np.load(out+'/sym.npz'); R=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']; L,B=96,24
for n in R:
    s=z[n+'_s']; k=(s>=0)&~z[n+'_tr']; c=np.r_[0,np.cumsum(k)]; i=np.arange(0,len(s)-L+1,L-B); i=i[(c[i+L]-c[i])==L]
    pos=(i[:,None]+np.arange(B,L)).ravel(); r=[]
    for o in range(0,6):
        w=4**np.arange(o) if o else np.array([],int)
        def ctx(p): return (s[p[:,None]-1-np.arange(o)]*w).sum(1).astype(int) if o else np.zeros(len(p),int)
        p=np.arange(8,len(s)); g=(z[n+'_tr'][p])&np.all([s[p-j]>=0 for j in range(o+1)],0); p=p[g]
        C=np.zeros((4**o,4)); np.add.at(C,(ctx(p),s[p]),1); P=(C+.25)/(C.sum(1,keepdims=True)+1)
        r.append(-np.log2(P[ctx(pos),s[pos]]).mean())
    # renewal view: waiting time between onsets of a big rise, 3-hour steps
    tr=z[n+'_tr']; on=np.flatnonzero((s[1:]==3)&(s[:-1]!=3)&tr[1:])+1; gap=np.diff(on); gap=gap[gap<400]
    N=400; h=np.bincount(gap,minlength=N+1)[1:N+1].astype(float); ker=np.array([1,2,3,2,1.])/9; f=np.convolve(h,ker,'same')+1e-6; f/=f.sum()
    Phi=np.r_[1,1-np.cumsum(f)[:-1]].clip(1e-12); mu=Phi.sum(); pi=Phi/mu
    A=np.array([np.r_[np.sqrt(f[m:]/Phi[m]),np.zeros(m)] for m in range(N)])   # quantum memory states
    ev=np.linalg.eigvalsh((A*pi[:,None]).T@A).clip(0); ev=np.sort(ev/ev.sum())[::-1]; H=lambda p:-(p[p>1e-15]*np.log2(p[p>1e-15])).sum()
    print(n,'held-out bits by order 0-5',np.round(r,4),'| events',len(gap),'classical memory bits',round(H(pi),2),'quantum',round(H(ev),2),'top-2,3,4 weight',np.round(np.cumsum(ev)[1:4],4))
