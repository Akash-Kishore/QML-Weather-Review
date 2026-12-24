"""Score saved operators with density matrices only; no project code. python -I -B verify_exp2_score.py fit.npz saved_result.npz"""
import sys,numpy as np
f,r=np.load(sys.argv[1]),np.load(sys.argv[2]); K=f['K']; tr=lambda A:A[...,0,0]+A[...,1,1]
def direct(K,w):                                    # K: symbol,2,2; w: windows,96
    rho=np.repeat(np.eye(2,dtype=complex)[None]/2,len(w),0); out=np.zeros(len(w)); Kd=K.conj().swapaxes(1,2)
    for t in range(96):
        A=np.array([[k@q@kd for k,kd in zip(K,Kd)] for q in rho]); p=tr(A).real; assert np.abs(p.sum(1)-1).max()<1e-9; i=np.arange(len(w)); q=p[i,w[:,t]]
        if t>=24: out-=np.log2(q)/72
        rho=A[i,w[:,t]]/q[:,None,None]
    return out
print('operators preserve probability within',max(np.abs(sum(k.conj().T@k for k in m)-np.eye(2)).max() for m in K)); v=[direct(m,f['va']).mean() for m in K]; print('validation scores match saved ones within',np.abs(np.array(v)-r['val'][0]).max(),'| same start chosen',np.argmin(v)==np.argmin(r['val'][0]))
d=direct(K[int(np.argmin(v))],f['te']); print('test: direct',round(d.mean(),6),'saved',round(float(r['best'][:,0].mean()),6),'| largest window difference',np.abs(d-r['best'][:,0]).max()); assert np.abs(d-r['best'][:,0]).max()<1e-4
