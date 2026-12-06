"""Matched 25-parameter Fourier and exact-statevector residual forecasters."""
import math

import numpy as np
import torch
from torch import nn

BITS = np.array([[(i >> (3 - q)) & 1 for q in range(4)] for i in range(16)])
Z_SIGNS = 1 - 2 * BITS
X_INDICES = [torch.tensor(np.arange(16) ^ (1 << (3 - q)), dtype=torch.long) for q in range(4)]
EDGES = ((0, 1), (2, 3), (1, 2), (3, 0))
CNOTS = [
    torch.tensor(np.arange(16) ^ (BITS[:, a] << (3 - b)), dtype=torch.long)
    for a, b in EDGES
]

def rotate_y(state, theta, q):
    batch = state.shape[0]
    a, b = state.reshape(batch, 1 << q, 2, 1 << (3 - q)).unbind(2)
    co = torch.cos(theta / 2).reshape(-1, 1, 1)
    si = torch.sin(theta / 2).reshape(-1, 1, 1)
    return torch.stack((co*a - si*b, si*a + co*b), dim=2).reshape(batch, 16)

def rotate_z(state, theta, q):
    batch = state.shape[0]
    a, b = state.reshape(batch, 1 << q, 2, 1 << (3 - q)).unbind(2)
    phase = torch.exp(0.5j*theta).reshape(-1, 1, 1)
    return torch.stack((a*phase.conj(), b*phase), dim=2).reshape(batch, 16)

def circuit(inputs, angles, use_cnot=True):
    complex_type = torch.complex64 if inputs.dtype == torch.float32 else torch.complex128
    state = torch.zeros((len(inputs), 16), dtype=complex_type)
    state[:, 0] = 1
    weights = angles.reshape(2, 2, 4)
    permutations = CNOTS if use_cnot else ()
    for block in weights:
        for q in range(4):
            state = rotate_y(state, math.pi*inputs[:, q], q)
        for q in range(4):
            state = rotate_z(state, block[0, q], q)
            state = rotate_y(state, block[1, q], q)
        for perm in permutations:
            state = state.index_select(1, perm)
    return state

def quantum_features(state):
    x = torch.stack([
        torch.sum((state.conj() * state.index_select(1, perm)).real, dim=1) for perm in X_INDICES
    ], dim=1)
    z = state.abs().square() @ torch.as_tensor(Z_SIGNS, dtype=state.real.dtype)
    return torch.cat((x, z), dim=1)

class Forecaster(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        self.mode = mode
        generator = torch.Generator().manual_seed(seed)
        initial = torch.empty(16).uniform_(-0.2, 0.2, generator=generator)
        self.map_weights = nn.Parameter(initial)
        self.head_weights = nn.Parameter(torch.zeros(8))
        self.head_bias = nn.Parameter(torch.zeros(()))

    def forward(self, u):
        if self.mode in ("ideal_quantum", "no_cnot"):
            features = quantum_features(circuit(u, self.map_weights, use_cnot=self.mode == "ideal_quantum"))
        elif self.mode == "fourier":
            x = math.pi * (u @ self.map_weights.reshape(4, 4).T)
            features = torch.cat((torch.sin(x), torch.cos(x)), dim=1)
        else:
            raise ValueError(self.mode)
        return features @ self.head_weights + self.head_bias

def basis_probabilities(state):
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    h4 = np.kron(np.kron(h, h), np.kron(h, h))
    prob = [np.square(np.abs(state @ h4.T)), np.square(np.abs(state))]
    return [p / p.sum(axis=1, keepdims=True) for p in prob]

def sampled_features(state, shots, random_seed):
    rng = np.random.default_rng(random_seed)
    out = [(rng.multinomial(shots, p) @ Z_SIGNS) / shots for p in basis_probabilities(state)]
    return np.concatenate(out, axis=1)

def dense_reference(u, w):
    identity = np.eye(2, dtype=complex)
    def gate(one, pos):
        full = np.array([[1.0]])
        for q in range(4):
            full = np.kron(full, one if pos == q else identity)
        return full
    def ry(theta):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        return np.array([[c, -s], [s, c]])
    def rz(theta):
        return np.diag([np.exp(-0.5j*theta), np.exp(0.5j*theta)])
    state = np.eye(16, dtype=complex)[:, 0]
    for block in w.reshape(2, 2, 4):
        for q in range(4):
            state = gate(ry(np.pi*u[q]), q) @ state
        for q in range(4):
            state = gate(rz(block[0,q]), q) @ state
            state = gate(ry(block[1,q]), q) @ state
        for control, target in EDGES:
            cn = np.zeros((16, 16))
            for source, bits in enumerate(BITS):
                dest = bits.copy()
                dest[target] = (dest[target]+bits[control]) % 2
                row = int("".join(str(b) for b in dest), 2)
                cn[row, source] = 1
            state = cn @ state
    ops = [np.array([[0.,1.],[1.,0.]]), np.diag([1., -1.])]
    expected = np.array([np.vdot(state, gate(op,q) @ state).real for op in ops for q in range(4)])
    return state, expected

def verify_circuit():
    rng = np.random.default_rng(774)
    u = rng.uniform(-1, 1, size=(5, 4))
    w = rng.uniform(-0.5, 0.5, size=16)
    wt = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    ut = torch.tensor(u, dtype=torch.float64)
    states = circuit(ut, wt)
    features = quantum_features(states)
    refs = [dense_reference(x, w) for x in u]
    amplitudes = np.stack([ref[0] for ref in refs])
    expectation = np.stack([ref[1] for ref in refs])
    state_error = float(np.max(np.abs(amplitudes - states.detach().numpy())))
    feature_error = float(np.max(np.abs(expectation - features.detach().numpy())))
    norm_error = float(np.max(np.abs(np.square(np.abs(amplitudes)).sum(axis=1) - 1)))
    assert max(state_error, feature_error, norm_error) < 1e-12
    (features.square().mean()).backward()
    numerical = []
    for i in range(len(w)):
        dw = np.zeros_like(w)
        dw[i] = 1e-6
        scores = [np.mean(np.square([dense_reference(x, wa)[1] for x in u])) for wa in (w+dw, w-dw)]
        numerical.append((scores[0]-scores[1]) / (2e-6))
    gradient_error = float(np.max(np.abs(wt.grad.detach().numpy() - numerical)))
    assert gradient_error < 1e-8
    probabilities = basis_probabilities(amplitudes)
    assert np.max(np.abs(np.concatenate([p @ Z_SIGNS for p in probabilities], axis=1)-expectation)) < 1e-12
    shot = sampled_features(amplitudes, 16384, 1234)
    assert np.max(np.abs(shot - expectation)) < 0.04
    counts = [sum(p.numel() for p in Forecaster(mode, 11).parameters()) for mode in ("fourier","ideal_quantum")]
    assert counts == [25, 25]
    return {"dense_cases": len(u), "amplitude_max_error": state_error, "expectation_max_error": feature_error,
            "norm_max_error": norm_error, "gradient_max_error": gradient_error, "matched_parameters": counts[0]}
