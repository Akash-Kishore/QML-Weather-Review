"""Checks of circuits.py on random and degenerate memories. NumPy only."""
import numpy as np,time; from circuits import *
g=np.random.default_rng(3); sh=np.array([.2,.6,.15,.05])
for d in(2,3,4):
    w=0
    for t in range(20):
        K=np.linalg.qr(g.normal(size=(4*d,d))+1j*g.normal(size=(4*d,d)))[0].reshape(4,d,d)
        if t>=17: K=np.zeros((4,d,d),complex); K[0]=np.eye(d)*.6; K[1]=np.diag(np.r_[.8,np.zeros(d-1)]); K[2]=np.diag(np.r_[0,np.full(d-1,.8)])
        Kp=pad(K,sh); assert np.allclose(np.einsum('xba,xbc->ac',Kp.conj(),Kp),np.eye(Kp.shape[1])); C=Circuit(Kp); G=basis(Kp.shape[1]); ideal=np.einsum('xab,ibc,xdc,jda->xij',Kp,G,Kp.conj(),G,optimize=True).real; t0=time.time(); w=max(w,np.abs(C.step(SETTINGS['no error'])-ideal).max()); tr=start(d)[1]
        for q in SETTINGS.values(): N=C.step(q); assert np.abs(N.sum(0)@tr-tr).max()<1e-10,'probability lost'
        F=C.step((.375,.9375*.8,.5,.375)); b,e=start(d)     # near-maximal errors: answers must become coin flips
    print(d,'states: circuit against model, largest difference',f'{w:.1e}','; near-maximal errors give symbol probabilities',np.round([(b@F[x])@e for x in range(4)],3),'; qubits',C.qubits,'two-qubit gates',C.two_qubit_gates,f'; {time.time()-t0:.2f} s')
