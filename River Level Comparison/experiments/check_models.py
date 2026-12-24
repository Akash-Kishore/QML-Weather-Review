import torch,time,numpy as np
from memory_models import *
torch.set_num_threads(1); x=torch.randint(4,(5,L))
for kind,d in(('classical',3),('quantum',2),('quantum',3)):
    m=Memory(kind,d,3,1); T=m.T(); nll=run(T,m.b0,m.e,x); auto=torch.autograd.grad((nll*W_SCORE).sum()*np.log(2),T,retain_graph=True)[0]; hand=run(T.detach(),m.b0,m.e,x,W_SCORE)[1]
    norm=(T.sum(1)@m.e-m.e).abs().max()
    msg=f'{kind} {d}: gradient error {(auto-hand).abs().max():.1e}, probabilities sum to one within {norm:.1e}'
    if kind=='quantum':   # direct density-matrix calculation
        K=torch.linalg.qr(torch.view_as_complex(m.P))[0].reshape(3,X,d,d)[0]; r=torch.eye(d,dtype=torch.complex128)/d; q=[]
        for s in x[0]: r=K[s]@r@K[s].conj().T; c=r.diagonal().sum().real; r=r/c; q.append(-c.log2())
        msg+=f', matches direct density matrix within {(torch.stack(q)-nll[0,0]).abs().max():.1e}'
    f=fast(T.detach(),m,x,W_SCORE); msg+=f', compiled version differs by {max((f[0]-nll).abs().max(),(f[1]-hand).abs().max()):.1e}'
    print(msg)
for kind,d in(('classical',5),('quantum',2),('quantum',4)):
    m=Memory(kind,d,20,1); T=m.T().detach(); y=torch.randint(4,(64,L)); t=time.time(); [fast(T,m,y,W_SCORE) for _ in range(5)]; print(kind,d,'ms per training step',round((time.time()-t)*200))
