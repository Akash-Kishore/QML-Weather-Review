"""Does every memory gate of the 3- and 4-state circuits need at most two two-qubit gates, up to a phase per level that the next question absorbs?
Test of Shende, Bullock and Markov (2004): a 4x4 gate U with determinant 1 needs at most two CNOTs exactly when tr(U YY U' YY) is real (U' = transpose).
A phase exp(i t ZZ) is searched that makes it real. python -B verify_exp5_gates.py fitdir"""
import sys,glob,numpy as np; from circuits import *
Y=np.array([[0,-1j],[1j,0]]); YY=np.kron(Y,Y); zz=np.array([1,-1,-1,1])
def im(U,t): V=np.exp(1j*t*zz)[:,None]*U; return np.trace(V@YY@V.T@YY).imag
n=0; w=0
for i in(1,2):
    for f in sorted(glob.glob(f'{sys.argv[1]}/*_{i}.npz')):
        z=np.load(f); C=Circuit(pad(z['K'],z['share']))
        for U in [C.second[a][0].conj().T@C.first[a] for a in(0,1)]+[C.V.conj().T@C.second[a][3+b] for a in(0,1) for b in(0,1)]:
            assert np.abs(U@U.conj().T-np.eye(4)).max()<1e-9; U=U/np.linalg.det(U)**.25; g=np.linspace(0,np.pi,181); v=[im(U,t) for t in g]; k=next((k for k in range(180) if v[k]==0 or v[k]*v[k+1]<=0),None); assert k is not None,'no phase found'; a,b=g[k],g[k+1]
            for _ in range(60): c=(a+b)/2; a,b=(a,c) if im(U,a)*im(U,c)<=0 else (c,b)
            w=max(w,abs(im(U,(a+b)/2))); n+=1
g=np.random.default_rng(0); Q=np.linalg.qr(g.normal(size=(4,4))+1j*g.normal(size=(4,4)))[0]; Q/=np.linalg.det(Q)**.25; CX=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]]); r=lambda:np.kron(*[np.linalg.qr(g.normal(size=(2,2))+1j*g.normal(size=(2,2)))[0] for _ in(0,1)]); T=r()@CX@r()@CX@r(); T=T/np.linalg.det(T)**.25
print(n,'memory gates checked, all possible with two two-qubit gates; largest remainder',f'{w:.1e}','| test itself: a built two-gate circuit gives',f'{abs(im(T,0)):.1e}','and a random gate without the phase',f'{abs(im(Q,0)):.2f}')
