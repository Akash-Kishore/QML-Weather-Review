"""How many adjustable numbers does each memory really have? Rank of the derivative of all sequence probabilities with respect to the parameters.
python -B count_parameters.py"""
import itertools, numpy as np, torch
from memory_models import Memory, X
torch.set_num_threads(1)
def rank(kind, d, n, seed):
    m = Memory(kind, d, 1, seed); P0 = m.P.detach().clone()
    def probs(p):
        m.P = p.reshape(P0.shape); T = m.T()[0]; B = m.b0[None]
        out = []
        for _ in range(n): B = torch.einsum('bi,xij->bxj', B, T).reshape(-1, T.shape[-1]); out.append(B @ m.e)
        return torch.cat(out)
    J = torch.autograd.functional.jacobian(probs, P0.reshape(-1), vectorize=True); J = J / J.norm(dim=0).clamp_min(1e-30); s = torch.linalg.svdvals(J); s = s / s[0]
    r = int((s > 1e-9).sum()); return r, float(s[r - 1]), float(s[r]) if r < len(s) else 0.
for kind, ds in (('quantum', (2, 3, 4)), ('classical', (2, 3, 4, 5))):
    for d in ds:
        for n in (4, 5): print(f'{kind} {d} states, sequences up to {n} steps: rank {[rank(kind, d, n, s) for s in (1, 2)]}; rule-file count {6 * d * d + 1 if kind == "quantum" else d * (X * d - 1)}, without operator phases {6 * d * d - 3 if kind == "quantum" else d * (X * d - 1)}')
