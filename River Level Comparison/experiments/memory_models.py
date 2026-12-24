"""Small sequence memories: classical (hidden Markov model) and quantum (one Kraus operator per symbol).
Both are written as real matrices T[symbol] acting on a state vector b, so they share the same scoring and gradient code."""
import numpy as np, torch
from numba import njit
torch.set_default_dtype(torch.float64)
X, L, WARM = 4, 96, 24

def basis(d):                                   # orthonormal Hermitian basis of d x d matrices
    G = []
    for i in range(d):
        E = np.zeros((d, d), complex); E[i, i] = 1; G.append(E)
        for j in range(i):
            for v in (1, 1j): E = np.zeros((d, d), complex); E[i, j] = v / 2**.5; E[j, i] = np.conj(v) / 2**.5; G.append(E)
    return torch.tensor(np.array(G))

class Memory:
    def __init__(s, kind, d, starts, seed):
        g = torch.Generator().manual_seed(seed); s.kind, s.d, s.M = kind, d, starts
        if kind == 'classical': s.D = d; s.e = torch.ones(d); s.b0 = torch.full((d,), 1. / d); s.P = (torch.randn(starts, d, X * d, generator=g) * .5).requires_grad_()
        else: s.D = d * d; s.G = basis(d); s.e = s.G.diagonal(dim1=1, dim2=2).sum(-1).real; s.b0 = s.e / d; s.P = torch.randn(starts, X * d, d, 2, generator=g).requires_grad_()
    def T(s):                                   # starts, symbol, from, to
        if s.kind == 'classical': return s.P.softmax(-1).reshape(s.M, s.d, X, s.d).transpose(1, 2)
        K = torch.linalg.qr(torch.view_as_complex(s.P))[0].reshape(s.M, X, s.d, s.d)
        A = torch.einsum('mxab,ibc,mxdc->mxiad', K, s.G, K.conj()); return torch.einsum('mxiad,jda->mxij', A, s.G).real

def run(T, b0, e, x, w=None, noise=0., states=False):
    """x: windows, length. Returns -log2 p per step (starts, windows, length); with w also the gradient of the weighted sum of -ln p."""
    M, _, D, _ = T.shape; B, n = x.shape; b = b0.expand(M, B, D); hist = []; C = []; ar = torch.arange(B); keep = []
    for t in range(n):
        a = (b[:, None] @ T)[:, x[:, t], ar]     # all four symbols at once, then the observed one
        c = (a @ e).clamp_min(1e-300)
        if w is not None: hist.append(b)
        b = a / c[..., None]
        if noise: b = (1 - noise) * b + noise * b0
        C.append(c)
        if states: keep.append(b)
    C = torch.stack(C, -1); nll = -C.log2()
    if states: return nll, torch.stack(keep, 2)
    if w is None: return nll
    g = torch.zeros(M, B, D); GA = [None] * n; bn = b
    for t in range(n - 1, -1, -1):
        c = C[..., t, None]; cur = hist[t + 1] if t + 1 < n else bn
        ga = (g - (g * cur).sum(-1, keepdim=True) * e - w[t] * e) / c; GA[t] = ga
        g = (ga[:, None] @ T.transpose(-1, -2))[:, x[:, t], ar]
    H, GA, flat = torch.stack(hist, 2).reshape(M, B * n, D), torch.stack(GA, 2).reshape(M, B * n, D), x.reshape(-1)
    dT = torch.stack([H[:, flat == k].transpose(1, 2) @ GA[:, flat == k] for k in range(X)], 1)
    return nll, dT

@njit(fastmath=True, cache=True)
def _fb(T, b0, e, x, w, grad):                  # compiled version of run()
    M, _, D, _ = T.shape; B, n = x.shape; nll = np.empty((M, B, n)); dT = np.zeros(T.shape); H = np.empty((n + 1, D)); C = np.empty(n); ga = np.empty(D); g = np.empty(D)
    for m in range(M):
        for r in range(B):
            H[0] = b0
            for t in range(n):
                K = T[m, x[r, t]]; a = H[t + 1]; a[:] = 0
                for i in range(D):
                    v = H[t, i]
                    for j in range(D): a[j] += v * K[i, j]
                c = 0.
                for j in range(D): c += a[j] * e[j]
                c = max(c, 1e-300); C[t] = c; nll[m, r, t] = -np.log2(c)
                for j in range(D): a[j] /= c
            if grad:
                g[:] = 0
                for t in range(n - 1, -1, -1):
                    k = x[r, t]; K = T[m, k]; dot = 0.
                    for j in range(D): dot += g[j] * H[t + 1, j]
                    for j in range(D): ga[j] = (g[j] - (dot + w[t]) * e[j]) / C[t]
                    for i in range(D):
                        v = H[t, i]; q = 0.
                        for j in range(D): dT[m, k, i, j] += v * ga[j]; q += K[i, j] * ga[j]
                        g[i] = q
    return nll, dT

@njit(cache=True)
def follow(T, b0, e, sym):                      # state after every step of one long record; restarts after a gap (symbol -1)
    M, _, D, _ = T.shape; out = np.full((M, len(sym), D), np.nan)
    for m in range(M):
        b = b0.copy()
        for t in range(len(sym)):
            if sym[t] < 0: b = b0.copy(); continue
            a = np.zeros(D)
            for i in range(D):
                for j in range(D): a[j] += b[i] * T[m, sym[t], i, j]
            b = a / max((a * e).sum(), 1e-300); out[m, t] = b
    return out

def fast(T, m, x, w=None):
    n, g = _fb(T.contiguous().numpy(), m.b0.numpy(), m.e.numpy().copy(), x.numpy(), np.zeros(x.shape[1]) if w is None else w.numpy(), w is not None)
    return torch.from_numpy(n), torch.from_numpy(g)

W_SCORE = torch.tensor([0.] * WARM + [1.] * (L - WARM))
def bits(T, m, x, noise=0.):
    if noise: return torch.cat([run(T, m.b0, m.e, q, noise=noise)[..., WARM:].mean(-1) for q in x.split(400)], 1)
    return fast(T, m, x)[0][..., WARM:].mean(-1)

def fit(kind, d, starts, seed, draw, steps=600, batch=64, em_x=None, val_x=None, em_steps=80):
    """draw(n) gives n random training windows. Returns T (starts, ...) and the memory object."""
    m = Memory(kind, d, starts, seed); lr = .1 if kind == 'classical' else .03
    opt = torch.optim.Adam([m.P], lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    for _ in range(steps):
        T = m.T()
        with torch.no_grad(): _, dT = fast(T.detach(), m, draw(batch), W_SCORE)
        opt.zero_grad(); (T * dT / (batch * (L - WARM))).sum().backward(); opt.step(); sch.step()
    with torch.no_grad():
        T = m.T().clone()
        if kind == 'classical' and em_x is not None:   # standard EM from the gradient solution; keep whichever validates better
            best, bv = T.clone(), bits(T, m, val_x).mean(1); one = torch.ones(L); E = T.clone()
            for i in range(em_steps):
                N = (E * -fast(E, m, em_x, one)[1]).clamp_min(0) + 1e-6; E = N / N.sum((1, 3), keepdim=True)
                if i % 10 == 9: v = bits(E, m, val_x).mean(1); u = v < bv; best[u] = E[u]; bv = torch.where(u, v, bv)
            T = best
    return T, m
