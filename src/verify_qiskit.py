"""
verify_qiskit.py - Proves the fast PyTorch simulator gives the same answers as Qiskit.

  1. Noiseless: compare trash-qubit fidelity with qiskit.quantum_info.Statevector.
  2. Noisy:     compare with Qiskit Aer density-matrix simulation using a depolarizing noise model.
Writes results/verification.json and the circuit diagram results/qae_circuit.png.
"""
import time

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


log("Loading libraries (Qiskit, Qiskit Aer, PyTorch) ...")
import json, os
import numpy as np
import torch
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qsim import build_qae_circuit, QiskitCircuitSimulator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def qiskit_fidelity(qc, xs, ws, trash, noise=None):
    bind = dict(zip(xs[0], xs[1]))
    bind.update(dict(zip(ws[0], ws[1])))
    bound = qc.assign_parameters(bind)
    if noise is None:
        probs = Statevector(bound).probabilities_dict()
    else:
        c = bound.copy()
        c.save_density_matrix()
        sim = AerSimulator(method="density_matrix", noise_model=noise)
        rho = sim.run(c, optimization_level=0).result().data()["density_matrix"]
        probs = rho.probabilities_dict()
    n = qc.num_qubits
    # Qiskit bitstrings are written qubit n-1 ... qubit 0
    return sum(p for b, p in probs.items() if all(b[n - 1 - q] == "0" for q in trash))


def check(diff, tol=1e-9):
    return f"max difference {diff:.1e}  {'OK' if diff < tol else 'MISMATCH'}"


def main():
    log("Libraries loaded.")
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(0)
    report = {}
    configs = [(4, 3), (6, 2), (8, 2)]
    for i, (n, reps) in enumerate(configs, 1):
        log(f"Step {i}/{len(configs)}: building the {n}-qubit circuit ({reps} layers) and 5 random inputs")
        qc, xp, wp = build_qae_circuit(n, reps)
        sim = QiskitCircuitSimulator(qc, xp, wp, n_trash=n // 2)
        X = rng.uniform(0, np.pi, (5, n))
        w = rng.uniform(-np.pi, np.pi, len(wp))

        log("    our simulator vs Qiskit Statevector (no noise) ...")
        ours = sim.fidelity(torch.tensor(X), torch.tensor(w)).numpy()
        ref = np.array([qiskit_fidelity(qc, (xp, x), (wp, w), sim.trash) for x in X])
        d = float(np.abs(ours - ref).max())
        report[f"noiseless_n{n}_reps{reps}_max_abs_diff"] = d
        log(f"    {check(d)}")

        log("    fast training path vs Qiskit Statevector ...")
        fast = sim.fidelity_fast(torch.tensor(X), torch.tensor(w)).numpy()
        d = float(np.abs(fast - ref).max())
        report[f"fastpath_n{n}_reps{reps}_max_abs_diff"] = d
        log(f"    {check(d)}")

        if n == 4:
            p1, p2 = 0.002, 0.02
            nm = NoiseModel()
            nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["ry"])
            nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
            log(f"    with gate noise (RY {p1}, CNOT {p2}) vs Qiskit Aer density matrix ...")
            ours_n = sim.noisy_fidelity(torch.tensor(X), torch.tensor(w), p1, p2)
            ref_n = np.array([qiskit_fidelity(qc, (xp, x), (wp, w), sim.trash, nm) for x in X])
            d = float(np.abs(ours_n - ref_n).max())
            report["noisy_n4_max_abs_diff"] = d
            log(f"    {check(d)}")

            log("    noise by 4000 random trajectories vs Qiskit Aer (this one takes a while) ...")
            traj = sim.trajectory_fidelity(torch.tensor(X), torch.tensor(w), p1, p2, n_traj=4000, seed=0)
            d = float(np.abs(traj - ref_n).max())
            report["trajectory_4000_vs_aer_max_abs_error"] = d
            log(f"    max error {d:.4f}  {'OK' if d < 0.02 else 'TOO LARGE'} (limit 0.02)")
            report["example_fidelities_ours"] = ours_n.round(6).tolist()
            report["example_fidelities_qiskit_aer"] = ref_n.round(6).tolist()

            log("    drawing the circuit to results/qae_circuit.png ...")
            qc.draw("mpl", fold=-1, filename=os.path.join(RES, "qae_circuit.png"))
            report["n4_reps3_gates"] = {"RY": sim.n_ry, "CX": sim.n_cx, "trainable_params": sim.n_weights,
                                        "depth": qc.depth()}

    with open(os.path.join(RES, "verification.json"), "w") as f:
        json.dump(report, f, indent=2)
    log("Saved results/verification.json")
    print(json.dumps(report, indent=2))
    ok = all(v < 1e-9 for k, v in report.items() if k.endswith("diff")) and report["trajectory_4000_vs_aer_max_abs_error"] < 0.02
    log("VERIFICATION " + ("PASSED" if ok else "FAILED"))


if __name__ == "__main__":
    main()
