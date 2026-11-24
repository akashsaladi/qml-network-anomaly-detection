"""
qsim.py - The quantum part of the project.

The quantum autoencoder (QAE) circuit is BUILT WITH QISKIT (build_qae_circuit).
To train it quickly on thousands of samples we simulate that exact Qiskit circuit with a
small batched, differentiable state-vector simulator written in PyTorch (QiskitCircuitSimulator).
It reads the gates directly from the Qiskit circuit, so there is one circuit definition.
verify_qiskit.py checks that this simulator agrees with Qiskit's own Statevector and with
Qiskit Aer's noisy density-matrix simulator (difference ~1e-15).

How the QAE detects anomalies
-----------------------------
  * Each network connection (k numbers after PCA) is loaded into k qubits with RY(angle) gates.
  * A trainable circuit U(theta) (Qiskit's RealAmplitudes ansatz) acts on all k qubits.
  * The last t qubits are "trash" qubits. Training on NORMAL traffic pushes U(theta) to squeeze
    all information into the first k-t "latent" qubits, leaving the trash qubits in |0...0>.
  * Anomaly score = 1 - P(trash qubits = |0...0>) = 1 - fidelity with the reference state.
    (On hardware this fidelity is measured directly or with a SWAP test.)
    Normal traffic compresses well -> score near 0. Attacks compress badly -> higher score.
"""
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

torch.set_default_dtype(torch.float64)


def build_qae_circuit(n_qubits, reps):
    """Feature map (RY per qubit) followed by a RealAmplitudes-style encoder with full entanglement:
    [RY layer] -> reps x ( [CX on every pair (i<j)] -> [RY layer] ).  Only RY and CX gates are used,
    and gates are written layer by layer so the simulator can merge each layer into one operation."""
    x = ParameterVector("x", n_qubits)
    theta = ParameterVector("theta", n_qubits * (reps + 1))
    qc = QuantumCircuit(n_qubits, name="QAE")
    for i in range(n_qubits):
        qc.ry(x[i], i)
    qc.barrier()
    k = 0
    for i in range(n_qubits):
        qc.ry(theta[k], i); k += 1
    for _ in range(reps):
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qc.cx(i, j)
        for i in range(n_qubits):
            qc.ry(theta[k], i); k += 1
    return qc, list(x), list(theta)


class QiskitCircuitSimulator:
    """Batched simulator for circuits made of RY and CX gates (real amplitudes, Qiskit qubit order)."""

    def __init__(self, qc, input_params, weight_params, n_trash):
        self.n = qc.num_qubits
        self.D = 2 ** self.n
        self.in_index = {p: i for i, p in enumerate(input_params)}
        self.w_index = {p: i for i, p in enumerate(weight_params)}
        self.ops = []
        for inst in qc.data:
            name = inst.operation.name
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if name == "barrier":
                continue
            if name == "ry":
                p = inst.operation.params[0]
                if p in self.in_index:
                    self.ops.append(("ry_x", qubits[0], self.in_index[p]))
                elif p in self.w_index:
                    self.ops.append(("ry_w", qubits[0], self.w_index[p]))
                else:
                    raise ValueError(f"unsupported parameter expression {p}")
            elif name == "cx":
                self.ops.append(("cx", qubits[0], qubits[1]))
            else:
                raise ValueError(f"unsupported gate {name}")
        idx = torch.arange(self.D)
        self._pairs = {}
        for q in range(self.n):
            i0 = idx[(idx >> q) & 1 == 0]
            self._pairs[q] = (i0, i0 | (1 << q))
        self._cx = {}
        # trash qubits = the last n_trash qubits; mask of basis states where all trash bits are 0
        self.trash = list(range(self.n - n_trash, self.n))
        mask = torch.ones(self.D, dtype=torch.bool)
        for q in self.trash:
            mask &= ((idx >> q) & 1) == 0
        self.zero_trash_mask = mask
        self.n_weights = len(weight_params)
        self.n_cx = sum(1 for o in self.ops if o[0] == "cx")
        self.n_ry = len(self.ops) - self.n_cx
        self._build_blocks()

    # ---- fast path: merge gates into layers (same maths, far fewer operations) ----
    def _build_blocks(self):
        """Group the circuit into: product-state encoding, then alternating
        (RY layer as one Kronecker-product matrix) and (CX block as one permutation)."""
        n_in = len(self.in_index)
        head = self.ops[:n_in]
        assert all(o[0] == "ry_x" and o[1] == o[2] for o in head), "feature map must be RY(x_i) on qubit i"
        self.enc_qubits = n_in
        self.blocks = []
        for op in self.ops[n_in:]:
            if op[0] == "cx":
                p = self._cx_perm(op[1], op[2])
                if self.blocks and self.blocks[-1][0] == "perm":
                    self.blocks[-1] = ("perm", self.blocks[-1][1][p])   # compose permutations
                else:
                    self.blocks.append(("perm", p))
            elif op[0] == "ry_w":
                if self.blocks and self.blocks[-1][0] == "ry" and op[1] not in self.blocks[-1][1]:
                    self.blocks[-1][1][op[1]] = op[2]
                else:
                    self.blocks.append(("ry", {op[1]: op[2]}))
            else:
                raise ValueError("data re-uploading not supported in fast path")

    def _product_state(self, X):
        c, s = torch.cos(X / 2), torch.sin(X / 2)
        v = torch.stack([c, s], dim=-1)               # (B, n, 2)
        psi = v[:, self.n - 1]
        for q in range(self.n - 2, -1, -1):           # qubit n-1 is the most significant bit
            psi = (psi[:, :, None] * v[:, q][:, None, :]).reshape(X.shape[0], -1)
        return psi

    def _ry_layer_matrix(self, layer, w):
        M = torch.ones(1, 1)
        for q in range(self.n - 1, -1, -1):
            if q in layer:
                th = w[layer[q]]
                c, s = torch.cos(th / 2), torch.sin(th / 2)
                m = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
            else:
                m = torch.eye(2)
            M = torch.kron(M, m)
        return M

    def unitary(self, w):
        """The full trainable encoder U(theta) as a D x D real matrix, built layer by layer:
        an RY layer is one Kronecker-product matrix, a block of CX gates is one permutation."""
        U = torch.eye(self.D)
        for kind, b in self.blocks:
            if kind == "perm":
                U = U[b, :]
            else:
                U = self._ry_layer_matrix(b, w) @ U
        return U

    def fidelity_fast(self, X, w):
        """Same result as fidelity(), but each RY layer is applied as small 2x2 tensor
        contractions on the (B, 2, 2, ..., 2) state and each CX block as one permutation."""
        X = torch.as_tensor(X)
        B, n = X.shape[0], self.n
        psi = self._product_state(X)
        for kind, b in self.blocks:
            if kind == "perm":
                psi = psi[:, b]
            else:
                t = psi.reshape((B,) + (2,) * n)
                for q, j in b.items():
                    c, s_ = torch.cos(w[j] / 2), torch.sin(w[j] / 2)
                    m = torch.stack([torch.stack([c, -s_]), torch.stack([s_, c])])
                    ax = 1 + (n - 1 - q)                    # tensor axis of qubit q
                    t = torch.movedim(torch.movedim(t, ax, -1) @ m.T, -1, ax)
                psi = t.reshape(B, -1)
        return (psi[:, self.zero_trash_mask] ** 2).sum(1)

    def trajectory_fidelity(self, X, w, p1, p2, n_traj=32, seed=0, batch=2000):
        """Noisy fidelity by Monte-Carlo Pauli trajectories (unbiased estimate of the
        depolarizing-noise density-matrix result). Depolarizing(lam) on k qubits = with prob. lam
        apply a uniformly random k-qubit Pauli (identity included). Y = i*X*Z; the global phase is
        irrelevant, so X*Z is applied."""
        X = torch.as_tensor(X)
        g = torch.Generator().manual_seed(seed)
        idx = torch.arange(self.D)
        out = []
        with torch.no_grad():
            for s0 in range(0, X.shape[0], batch):
                Xb = X[s0:s0 + batch]
                B = Xb.shape[0]
                acc = torch.zeros(B)
                for _ in range(n_traj):
                    psi = torch.zeros(B, self.D); psi[:, 0] = 1.0
                    for op in self.ops:
                        psi = self._apply(psi, op, Xb, w)
                        qs, lam = ([op[1], op[2]], p2) if op[0] == "cx" else ([op[1]], p1)
                        if lam <= 0:
                            continue
                        hit = torch.rand(B, generator=g) < lam
                        for q in qs:
                            pa = torch.randint(0, 4, (B,), generator=g)   # 0=I 1=X 2=Y 3=Z
                            xm = hit & ((pa == 1) | (pa == 2))
                            zm = hit & ((pa == 3) | (pa == 2))
                            flip = idx ^ (1 << q)
                            # Z first, then X  (Y ~ X Z up to global phase)
                            sign = torch.where(((idx >> q) & 1) == 1, -1.0, 1.0)
                            psi = torch.where(zm[:, None], psi * sign, psi)
                            psi = torch.where(xm[:, None], psi[:, flip], psi)
                    acc += (psi[:, self.zero_trash_mask] ** 2).sum(1)
                out.append(acc / n_traj)
        return torch.cat(out).numpy()

    def _cx_perm(self, c, t):
        if (c, t) not in self._cx:
            idx = torch.arange(self.D)
            self._cx[(c, t)] = torch.where(((idx >> c) & 1) == 1, idx ^ (1 << t), idx)
        return self._cx[(c, t)]

    # ---- gate application on the last axis of a (..., D) tensor ----
    def _ry(self, v, q, theta):
        i0, i1 = self._pairs[q]
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        if theta.dim() > 0:                  # per-sample angle -> shape (B, 1, ...) for broadcasting
            shape = (-1,) + (1,) * (v.dim() - 1)
            c, s = c.reshape(shape), s.reshape(shape)
        a0, a1 = v[..., i0], v[..., i1]
        out = v.clone()
        out[..., i0] = c * a0 - s * a1
        out[..., i1] = s * a0 + c * a1
        return out

    def _apply(self, v, op, X, w):
        kind, q, j = op
        if kind == "ry_x":
            return self._ry(v, q, X[:, j])
        if kind == "ry_w":
            return self._ry(v, q, w[j])
        return v[..., self._cx_perm(q, j)]

    # ---- noiseless state-vector simulation ----
    def statevector(self, X, w):
        X = torch.as_tensor(X)
        B = X.shape[0]
        psi = torch.zeros(B, self.D)
        psi[:, 0] = 1.0
        for op in self.ops:
            psi = self._apply(psi, op, X, w)
        return psi

    def fidelity(self, X, w):
        """P(trash qubits = |0..0>) for each sample (differentiable)."""
        psi = self.statevector(X, w)
        return (psi[:, self.zero_trash_mask] ** 2).sum(1)

    # ---- noisy density-matrix simulation (depolarizing noise after every gate) ----
    def _gate_rho(self, rho, op, X, w):
        # rho -> U rho U^T  (real gates); apply to rows then to columns
        r = self._apply(rho, op, X, w)
        r = self._apply(r.transpose(1, 2), op, X, w)
        return r

    def _twirl(self, rho, q):
        """(rho + X rho X + Y rho Y + Z rho Z)/4 on qubit q  (= I/2 (x) Tr_q rho)."""
        i0, i1 = self._pairs[q]
        perm = torch.arange(self.D)
        perm[i0], perm[i1] = i1, i0
        sign = torch.ones(self.D)
        sign[i1] = -1.0
        Xr = rho[:, perm][:, :, perm]
        Zr = rho * sign.view(1, -1, 1) * sign.view(1, 1, -1)
        Yr = Xr * (sign[perm].view(1, -1, 1) * sign[perm].view(1, 1, -1))  # Y = i X Z, real form
        return (rho + Xr + Yr + Zr) / 4

    def _depolarize(self, rho, qubits, lam):
        if lam <= 0:
            return rho
        tw = rho
        for q in qubits:
            tw = self._twirl(tw, q)
        return (1 - lam) * rho + lam * tw

    def noisy_fidelity(self, X, w, p1, p2, batch=512):
        """Fidelity under depolarizing noise: p1 after each RY, p2 after each CX (Qiskit convention)."""
        X = torch.as_tensor(X)
        out = []
        with torch.no_grad():
            for s in range(0, X.shape[0], batch):
                Xb = X[s:s + batch]
                B = Xb.shape[0]
                rho = torch.zeros(B, self.D, self.D)
                rho[:, 0, 0] = 1.0
                for op in self.ops:
                    rho = self._gate_rho(rho, op, Xb, w)
                    if op[0] == "cx":
                        rho = self._depolarize(rho, [op[1], op[2]], p2)
                    else:
                        rho = self._depolarize(rho, [op[1]], p1)
                diag = torch.diagonal(rho, dim1=1, dim2=2)
                out.append(diag[:, self.zero_trash_mask].sum(1))
        return torch.cat(out).numpy()
