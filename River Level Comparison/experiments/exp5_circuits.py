"""Experiment 5A: two-qubit gates per 3-hour step of the direct circuit, compiled by Qiskit. python -B exp5_circuits.py fitdir workers"""
import os,sys,glob,time,warnings; os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',QISKIT_PARALLEL='FALSE'); warnings.filterwarnings('ignore')
import numpy as np; from circuits import *
def job(a):
    f,q,name=a; from qiskit import QuantumCircuit,transpile; from qiskit.circuit.library import Isometry; from qiskit.quantum_info import Operator
    Z=np.load(f); K=pad(Z['K'],Z['share']); d=K.shape[1]; n=int(np.log2(d)); V=K.reshape(4*d,d); c=QuantumCircuit(n+2); c.append(Isometry(V,0,0),list(range(n))+[n,n+1]); best=(9e9,)
    for s in range(3):
        t=transpile(c.decompose(reps=1) if s==2 else c,basis_gates=['cx','u'],optimization_level=3,seed_transpiler=s); W=Operator(t).data[:,:d]; ph=np.vdot(V,W); err=np.abs(W-V*ph/abs(ph)).max(); assert err<1e-6,err; best=min(best,(t.count_ops().get('cx',0),t.depth()))
    return q,name,*best
if __name__=='__main__':
    from multiprocessing import Pool
    d_,w=sys.argv[1],int(sys.argv[2]); t=time.time(); J=[(f,q,os.path.basename(f)[:-6]) for q,i in((2,0),(3,1),(4,2)) for f in sorted(glob.glob(f'{d_}/*_{i}.npz'))]
    with Pool(w) as p: R=p.map(job,J,chunksize=2)
    for q in(2,3,4):
        v=np.array([r[2:] for r in R if r[0]==q]); f=next(x[0] for x in J if x[1]==q); Z=np.load(f); C=Circuit(pad(Z['K'],Z['share'])); print(f'{q} states: direct circuit {C.n+2} qubits, two-qubit gates {np.median(v[:,0]):.0f} ({v[:,0].min()}-{v[:,0].max()}), 2 readings | measure-and-adapt {C.qubits} qubits, {C.two_qubit_gates} two-qubit gates, {C.measurements} readings | {len(v)} rivers')
    print(f'{time.time()-t:.0f} s')
