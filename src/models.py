"""
models.py - All anomaly detectors. Every detector is trained on NORMAL traffic only and
returns an anomaly score (higher = more suspicious).

Quantum:   QuantumAutoencoder        (Qiskit circuit, trash-qubit fidelity score)
Classical: Autoencoder (AE)          (standard neural autoencoder)
           TinyAutoencoder           (AE with about as many parameters as the QAE)
           One-Class SVM, Isolation Forest
Proposed:  fuse_scores               (Quantum-Classical score Fusion, QCF)
"""
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from qsim import build_qae_circuit, QiskitCircuitSimulator

torch.set_default_dtype(torch.float64)


class QuantumAutoencoder:
    def __init__(self, n_qubits=4, n_trash=2, reps=3, epochs=12, batch=500, lr=0.05, seed=0, restarts=3):
        self.n, self.t, self.reps = n_qubits, n_trash, reps
        self.restarts = restarts
        self.epochs, self.batch, self.lr, self.seed = epochs, batch, lr, seed
        self.qc, xp, wp = build_qae_circuit(n_qubits, reps)
        self.sim = QiskitCircuitSimulator(self.qc, xp, wp, n_trash)
        self.n_params = len(wp)

    def fit(self, A):
        """A: angle-encoded normal training data, shape (N, n_qubits), values in [0, pi].
        Trains from `restarts` random initialisations and keeps the one with the lowest final
        training cost (label-free model selection; reduces sensitivity to local minima)."""
        best = None
        t0 = time.time()
        for r in range(self.restarts):
            w, curve = self._fit_once(A, seed=self.seed * 1000 + r)
            if best is None or curve[-1] < best[1][-1]:
                best = (w, curve)
        self.w, self.loss_curve = best
        self.train_time = time.time() - t0
        return self

    def _fit_once(self, A, seed):
        g = torch.Generator().manual_seed(seed)
        w = ((torch.rand(self.n_params, generator=g) * 2 - 1) * np.pi).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=self.lr)
        X = torch.as_tensor(A)
        curve = []
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            tot = 0.0
            for s in range(0, len(X), self.batch):
                xb = X[perm[s:s + self.batch]]
                loss = 1 - self.sim.fidelity_fast(xb, w).mean()   # cost = 1 - average fidelity
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(xb)
            curve.append(tot / len(X))
        return w.detach(), curve

    def score(self, A):
        with torch.no_grad():
            return 1 - self.sim.fidelity_fast(torch.as_tensor(A), self.w).numpy()

    def noisy_score(self, A, p1, p2, n_traj=64, seed=0):
        """1 - fidelity under depolarizing gate noise (Monte-Carlo Pauli trajectories)."""
        f = self.sim.trajectory_fidelity(torch.as_tensor(A), self.w, p1, p2, n_traj=n_traj, seed=seed)
        return 1 - np.clip(f, 0, 1)


class _AENet(nn.Module):
    def __init__(self, d, hidden, latent):
        super().__init__()
        enc, dec, prev = [], [], d
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.Tanh()]; prev = h
        enc += [nn.Linear(prev, latent), nn.Tanh()]
        prev = latent
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.Tanh()]; prev = h
        dec += [nn.Linear(prev, d)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


class Autoencoder:
    """Score = mean squared reconstruction error."""

    def __init__(self, hidden=(32, 16), latent=2, epochs=40, batch=128, lr=1e-3, seed=0):
        self.hidden, self.latent = hidden, latent
        self.epochs, self.batch, self.lr, self.seed = epochs, batch, lr, seed

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.net = _AENet(X.shape[1], self.hidden, self.latent)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        X = torch.as_tensor(X)
        g = torch.Generator().manual_seed(self.seed)
        t0 = time.time()
        self.loss_curve = []
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            tot = 0.0
            for s in range(0, len(X), self.batch):
                xb = X[perm[s:s + self.batch]]
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(xb)
            self.loss_curve.append(tot / len(X))
        self.train_time = time.time() - t0
        return self

    def score(self, X):
        with torch.no_grad():
            X = torch.as_tensor(X)
            return ((self.net(X) - X) ** 2).mean(1).numpy()


def TinyAutoencoder(latent=2, **kw):
    """Single-layer autoencoder d -> latent -> d (about the same parameter count as the QAE)."""
    return Autoencoder(hidden=(), latent=latent, lr=1e-2, **kw)


class SklearnDetector:
    def __init__(self, kind, seed=0):
        self.kind, self.seed = kind, seed

    def fit(self, X):
        t0 = time.time()
        if self.kind == "ocsvm":
            self.m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(X)
            self.n_params = int(self.m.support_vectors_.size + len(self.m.dual_coef_.ravel()))
        else:
            self.m = IsolationForest(n_estimators=200, random_state=self.seed).fit(X)
            self.n_params = int(sum(e.tree_.node_count for e in self.m.estimators_) * 2)
        self.train_time = time.time() - t0
        return self

    def score(self, X):
        return -self.m.decision_function(X)


def fuse_scores(score_list_val, score_list_eval):
    """Quantum-Classical score Fusion (QCF).

    Each detector's score is converted to a z-score using the mean / std of that detector on
    NORMAL validation traffic (no attack labels needed), then the z-scores are averaged.
    This puts the quantum fidelity score and the classical reconstruction error on the same scale.
    """
    zs_val, zs_eval = [], []
    for v, e in zip(score_list_val, score_list_eval):
        mu, sd = v.mean(), v.std() + 1e-12
        zs_val.append((v - mu) / sd)
        zs_eval.append({k: (x - mu) / sd for k, x in e.items()})
    fused_val = np.mean(zs_val, axis=0)
    fused_eval = {k: np.mean([z[k] for z in zs_eval], axis=0) for k in zs_eval[0]}
    return fused_val, fused_eval
