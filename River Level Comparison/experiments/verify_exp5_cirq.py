"""Independent check of the circuit and the error model: every gate and error channel applied one by one by Cirq, readings followed branch by branch.
python -B verify_exp5_cirq.py fitdir RIVER states setting"""
import os,sys,time; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'); import numpy as np,cirq
from circuits import Circuit,pad,SETTINGS,start,ry
f,n,q,s=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; t0=time.time(); Z=np.load(f'{f}/{n}_{q-2}.npz'); K=pad(Z['K'],Z['share']); C=Circuit(K); p1,p2,pm,pw=SETTINGS[s]; m=C.n; STEPS=3 if m==1 else 2
Qs=cirq.LineQubit.range(m+1); A=Qs[0]; mem=Qs[1:][::-1]; sim=cirq.DensityMatrixSimulator(dtype=np.complex128)      # A = extra qubit; mem[0] = lowest memory bit
e1=cirq.depolarize(1.5*p1); ew=cirq.depolarize(1.5*pw); e2=cirq.depolarize(1.25*p2,n_qubits=2)                       # Cirq counts the chance of a real Pauli error: infidelity x (d+1)/d
def ask(theta):
    ops=[]
    if m==1: rot,ctl=[(theta[0]+theta[1])/2,(theta[0]-theta[1])/2],[0]
    else: rot,ctl=[sum(theta)/4,(theta[0]-theta[1]+theta[2]-theta[3])/4,(theta[0]-theta[1]-theta[2]+theta[3])/4,(theta[0]+theta[1]-theta[2]-theta[3])/4],[0,1,0]
    for i,t in enumerate(rot):
        ops+=[cirq.ry(t)(A),e1(A)]
        if i<len(ctl): ops+=[cirq.CZ(A,mem[ctl[i]]),e2(A,mem[ctl[i]])]
    return ops
def turn(U): return [cirq.MatrixGate(U)(*Qs[1:])]+([e2(*Qs[1:]),e2(*Qs[1:])] if m==2 else [])+[e1(b) for b in mem for _ in range(1 if m==1 else 3)]
def go(rho,ops):                                     # rho: unnormalised matrix on extra qubit x memory
    w=np.trace(rho).real; return w*sim.simulate(cirq.Circuit([cirq.I(b) for b in Qs]+ops),qubit_order=Qs,initial_state=(rho/w+(rho/w).conj().T)/2).final_density_matrix
def read(rho):                                       # recorded answer -> memory with a fresh extra qubit
    d=2**m; B=[rho[:d,:d],rho[d:,d:]]; fresh=lambda r:np.kron(np.diag([1.,0]),r); return [fresh((1-pm)*B[a]+pm*B[1-a]) for a in(0,1)]
after=lambda a:([cirq.Z(mem[-1])] if a else [])+[ew(b) for b in mem]
V=C.V
def step(rho):
    out=[None]*4
    for a,r in enumerate(read(go(rho,ask(C.angles[0])))):
        r=go(r,after(a)+turn(C.second[a][0].conj().T@C.first[a]))
        for b,v in enumerate(read(go(r,ask(C.angles[1+a])))): out[2*a+b]=go(v,after(b)+turn(V.conj().T@C.second[a][3+b]))
    return out
d=2**m; V=C.V; first=np.zeros((d,d),complex); first[:q,:q]=np.eye(q)/q; P=np.zeros((4,)*STEPS); level={():np.kron(np.diag([1.,0]),V.conj().T@first@V)}
for _ in range(STEPS): level={k+(x,):r for k,v in level.items() for x,r in enumerate(step(v))}
for k,r in level.items(): P[k]=np.trace(r).real
T=C.step(SETTINGS[s]); b0,e=start(q); M=np.zeros_like(P); KP=np.zeros_like(P)
for x in np.ndindex(*P.shape):
    b=b0; r=first
    for y in x: b=b@T[y]; r=K[y]@r@K[y].conj().T
    M[x]=b@e; KP[x]=np.trace(r).real
print(f'{n} {q} states, {s}: chances of all {P.size} sequences of {STEPS} steps; Cirq against my error model, largest difference {np.abs(P-M).max():.1e}; against the error-free model {np.abs(P-KP).max():.1e}; total {P.sum():.6f}; {time.time()-t0:.0f} s'); assert np.abs(P-M).max()<1e-6
