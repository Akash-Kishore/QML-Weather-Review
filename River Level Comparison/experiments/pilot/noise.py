# How much per-step qubit noise can the compact quantum memory take before the classical one wins?
import sys,glob,re,numpy as np
from concurrent.futures import ProcessPoolExecutor
o=sys.argv[1]; z=np.load(o+'/sym.npz'); R=['FortDodge','CedarRapids','ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']; L,U=96,24
def best(kind,d,r):
    b=None
    for f in glob.glob(f'{o}/fit_{kind}_{d}_*_*.npz'):
        g=np.load(f); i=r*4+g['train'][r*4:r*4+4].argmin()
        if b is None or g['train'][i]<b[0]: b=(g['train'][i],g['K'][i],np.nanmean(g['test'][i]))
    return b
def run(r):
    s=z[R[r]+'_s']; k=(s>=0)&~z[R[r]+'_tr']; c=np.r_[0,np.cumsum(k)]; i=np.arange(0,len(s)-L+1,L-U); i=i[(c[i+L]-c[i])==L]; x=s[i[:,None]+np.arange(L)]; res=[]
    for d in (2,3):
        K=best('hqmm',d,r)[1]; I=np.eye(d)/d
        for p in (0,.003,.01,.02,.03,.05,.1,.2):
            b=np.broadcast_to(I.astype(complex),(len(x),d,d)); t=0
            for j in range(L):
                A=K[x[:,j]]; b=np.einsum('nwij,njk,nwlk->nil',A,b,A.conj()); q=np.trace(b,axis1=1,axis2=2).real.clip(1e-12); b=b/q[:,None,None]; b=(1-p)*b+p*I
                if j>=U: t=t-np.log2(q)
            res.append((t/(L-U)).mean()-best('hmm',d,r)[2])
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(8) as e: a=np.array(list(e.map(run,range(8))))
    P=(0,.003,.01,.02,.03,.05,.1,.2)
    for h,d in enumerate((2,3)):
        for j,p in enumerate(P): v=a[:,h*8+j]; print(f'{d} states, noise {p:.3f}/step: quantum - classical {v.mean():+.4f} bits, quantum better on {(v<0).sum()}/8')
