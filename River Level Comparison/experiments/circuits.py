"""The measure-and-adapt circuit for a small quantum memory, and its action with hardware errors.
One 3-hour step = two yes/no measurements on one extra qubit; the second and all later gates depend on the recorded answers.
Everything is kept as matrices on extra qubit x memory, so the result is exact, not sampled."""
import numpy as np
def basis(d):                                           # same basis as memory_models.basis, without torch
    G=[]
    for i in range(d):
        E=np.zeros((d,d),complex); E[i,i]=1; G.append(E)
        for j in range(i):
            for v in(1,1j): E=np.zeros((d,d),complex); E[i,j]=v/2**.5; E[j,i]=np.conj(v)/2**.5; G.append(E)
    return np.array(G)
I2=np.eye(2); Zp=np.diag([1.,-1.]); PAULI=[I2,np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),Zp]
SETTINGS={'no error':(0,0,0,0),**{f'e={e}':(e/10,e,e,e) for e in(.0003,.001,.003,.01,.03)},'ion trap':(3e-5,8e-4,5e-4,6e-4),'superconducting good':(2e-4,2.7e-3,4e-3,3e-3),'superconducting poor':(2e-4,1.6e-2,3e-2,1e-2)}
def ry(t): return np.array([[np.cos(t/2),-np.sin(t/2)],[np.sin(t/2),np.cos(t/2)]])
def complete(U,ok):                                    # replace columns that are not ok by an orthonormal completion
    if ok.all(): return U
    U=U.copy(); Q=np.linalg.svd(U[:,ok],full_matrices=True)[0][:,ok.sum():]; U[:,~ok]=Q; return U
def pad(K,share):                                      # 3 states live in 2 qubits; the unused 4th level only matters once errors leak into it
    if K.shape[1]!=3: return K
    P=np.zeros((4,4,4),complex); P[:,:3,:3]=K; P[:,3,3]=np.sqrt(share); return P
def split(A,B):                                        # A'A + B'B = 1  ->  A = Ua cos W', B = Ub sin W'
    lam,W=np.linalg.eigh(A.conj().T@A); c=np.sqrt(lam.clip(0,1)); s=np.sqrt((1-lam).clip(0,1)); f=lambda M,x:complete(np.where(x>1e-7,M@W/np.where(x>1e-7,x,1),0),x>1e-7); return W,c,s,f(A,c),f(B,s)
class Circuit:
    def __init__(s,K):
        s.d=K.shape[1]; s.n=int(np.log2(s.d)); assert 2**s.n==s.d; d=s.d; P=[]; roots=[]
        for a in(0,1): U,S,Vh=np.linalg.svd(np.concatenate([K[2*a],K[2*a+1]]),full_matrices=False); P.append((U@Vh).reshape(2,d,d)); roots.append(Vh.conj().T@np.diag(S)@Vh)      # K[x] = P[a][b] root[a]
        s.V,s.c,s.s,Ua,Ub=split(*roots); s.first=(Ua,Ub); s.second=[split(*p) for p in P]; s.angles=[2*np.arctan2(s.s,s.c)]+[2*np.arctan2(q[2],q[1]) for q in s.second]
    def rotations(s,theta):
        if s.n==1: return [(theta[0]+theta[1])/2,(theta[0]-theta[1])/2],[0]
        b0,b1=np.arange(4)&1,np.arange(4)>>1; M=np.stack([np.ones(4),(-1.)**b0,(-1.)**(b0+b1),(-1.)**b1],1); return list(np.linalg.solve(M,theta)),[0,1,0]      # controls: memory qubit 0 = lowest bit
    def step(s,setting):
        """real matrices T[x][i,j] in the basis of memory_models.basis(d): recorded symbol x, errors included.
        The last gate of a step is merged with the first gate of the next one (the turn by V), so it is counted once."""
        p1,p2,pm,pw=setting; d,n=s.d,s.n; q1,q2,qw=2*p1,p2*4/3,2*pw; I=np.eye(d)
        mem=lambda O,q:np.kron(np.eye(2**(n-1-q)),np.kron(O,np.eye(2**q)))
        def one(r,ops,q): return (1-q)*r+q/4*sum(o@r@o.conj().T for o in ops) if q else r
        anc=[np.kron(p,I) for p in PAULI]; mq=[[np.kron(I2,mem(p,q)) for p in PAULI] for q in range(n)]; both=[[a@m for a in anc for m in mq[q]] for q in range(n)]; alone=[[mem(p,q) for p in PAULI] for q in range(n)]; pair=[a@b for a in alone[0] for b in alone[-1]]
        def two(r,ops): return (1-q2)*r+q2/16*sum(o@r@o.conj().T for o in ops) if q2 else r
        cz=[np.diag(np.concatenate([np.ones(d),np.diag(mem(Zp,q))])) for q in range(n)]
        def question(rho,theta):                       # returns the unnormalised memory after recorded answer 0 and 1
            R,C=s.rotations(theta); r=np.kron(np.diag([1.,0]),rho)
            for k,t in enumerate(R):
                G=np.kron(ry(t),I); r=one(G@r@G.T,anc,q1)
                if k<len(C): r=two(cz[C[k]]@r@cz[C[k]],both[C[k]])
            o=[r[:d,:d],r[d:,d:]]; o=[(1-pm)*o[0]+pm*o[1],(1-pm)*o[1]+pm*o[0]]; Zc=mem(Zp,n-1); o[1]=Zc@o[1]@Zc           # last controlled gate replaced by a gate chosen from the recorded answer
            for q in range(n): o=[one(v,alone[q],qw) for v in o]
            return o
        def turn(rho,U):                               # a unitary on the memory: one gate for 1 qubit, two two-qubit gates for 2 qubits
            r=U@rho@U.conj().T
            if n==2: r=two(two(r,pair),pair)
            for q in range(n):
                for _ in range(1 if n==1 else 3): r=one(r,alone[q],q1)
            return r
        G=basis(d); T=np.zeros((4,d*d,d*d)); V=s.V
        for i,g in enumerate(G):
            for a,r in enumerate(question(V.conj().T@g@V,s.angles[0])):
                W=s.second[a][0]
                for b,q in enumerate(question(turn(r,W.conj().T@s.first[a]),s.angles[1+a])): f=V@turn(q,V.conj().T@s.second[a][3+b])@V.conj().T; T[2*a+b,i]=np.einsum('ab,jba->j',f,G).real
        return T
    two_qubit_gates=property(lambda s:2 if s.n==1 else 10); measurements=2; qubits=property(lambda s:s.n+1)
def start(d_model):
    """fresh memory (all model states equally likely) in the same basis"""
    d=2 if d_model==2 else 4; return np.einsum('jaa->j',basis(d)[:,:d_model,:d_model]).real/d_model, np.einsum('jaa->j',basis(d)).real
