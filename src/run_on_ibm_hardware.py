"""
run_on_ibm_hardware.py - Run the trained quantum autoencoder (QAE) anomaly detector on a real
IBM Quantum computer (or, with --dry-run, on an offline noisy copy of one).

What this script does, in plain words
-------------------------------------
1. Loads NSL-KDD and builds the same 8-qubit angle encoding as the main experiment
   (data.make_split(ds, 8, seed=0)).
2. Trains the seed-0 QAE (8 qubits, 4 trash qubits, 3 repetitions) on normal training traffic,
   exactly like the main experiment, and saves its 32 weights to
   results/hardware/qae_seed0_weights.npy. Next time the saved weights are reused
   (pass --retrain to train again).
3. Picks a small, balanced test set from KDDTest+ (half normal, half attack, fixed random seed)
   and some NORMAL validation records. The validation records set the alarm threshold
   (95th percentile of their anomaly scores, as in the paper).
4. Builds the QAE circuit with the trained weights fixed, adds measurements on ONLY the 4 trash
   qubits (4-bit classical register "trash"). For each record the input angles x are plugged in.
   fidelity = counts['0000'] / shots,  anomaly score = 1 - fidelity.
5. Transpiles the circuit for the chosen device (preset pass manager, optimization_level=3) and
   reports the number of 2-qubit gates (ECR / CZ / CX) and depth. The logical circuit has
   84 CX gates (28 pairs x 3 repetitions, full entanglement); anything above that is routing
   (SWAP) overhead because real chips only connect neighbouring qubits.
6. Runs everything as ONE Sampler job (SamplerV2, "job mode", works on the free Open Plan):
   one PUB = (transpiled circuit, table of input angles for every record).
   By default the circuit is transpiled once and every record re-uses the same physical qubits;
   --per-record-circuits instead binds and transpiles one separate circuit per record.
7. Compares, on the same records: the ideal noiseless score (exact simulation, models.score)
   versus the hardware (or fake-noisy) score. Reports ROC-AUC, F1 at the threshold, and the
   Pearson correlation between ideal and hardware fidelities, plus QPU usage if IBM reports it.
8. Saves results/hardware/<backend>_<timestamp>.json (summary) and
   results/hardware/<backend>_<timestamp>_scores.csv (one row per record).

Modes
-----
  --dry-run            Fully offline. Uses a fake 127-qubit IBM device from
                       qiskit_ibm_runtime.fake_provider (default FakeBrisbane) with its realistic
                       noise model, simulated locally by Qiskit Aer. No account, no internet.
  --backend ibm_xxx    Real hardware, the named device.
  --least-busy         Real hardware, the least busy device your account can use.

Real mode uses QiskitRuntimeService() with an account you saved ONCE yourself with
QiskitRuntimeService.save_account(...) (see docs/IBM_Hardware_Guide.md). This script never asks
for, prints or stores an API key, and never calls save_account.

Examples (run from the project root)
------------------------------------
  python src/run_on_ibm_hardware.py --dry-run --n-records 60 --n-val 40 --shots 1000
  python src/run_on_ibm_hardware.py --least-busy
  python src/run_on_ibm_hardware.py --backend ibm_brisbane --n-records 200 --n-val 100 --dd
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "hardware")
WEIGHTS = os.path.join(OUT, "qae_seed0_weights.npy")

N_QUBITS, N_TRASH, REPS, SEED = 8, 4, 3, 0
THRESH_PCT = 95
LOGICAL_CX = REPS * N_QUBITS * (N_QUBITS - 1) // 2      # 84


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the trained 8-qubit QAE anomaly detector on IBM Quantum hardware "
                    "(or offline on a fake noisy IBM backend with --dry-run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--dry-run", action="store_true",
                       help="offline test on a fake IBM backend with its noise model (no account needed)")
    where.add_argument("--backend", help="name of a real IBM device, e.g. ibm_brisbane")
    where.add_argument("--least-busy", action="store_true",
                       help="use the least busy real device available to your saved account")
    p.add_argument("--fake-backend", default="FakeBrisbane",
                   help="fake device class from qiskit_ibm_runtime.fake_provider used by --dry-run")
    p.add_argument("--n-records", type=int, default=200,
                   help="number of KDDTest+ records to score (half normal, half attack)")
    p.add_argument("--n-val", type=int, default=100,
                   help="number of normal validation records used for the 95th-percentile threshold")
    p.add_argument("--shots", type=int, default=1000, help="measurement shots per record")
    p.add_argument("--subset-seed", type=int, default=0, help="random seed for choosing records")
    p.add_argument("--retrain", action="store_true", help="retrain the QAE even if saved weights exist")
    p.add_argument("--per-record-circuits", action="store_true",
                   help="bind and transpile one separate circuit per record (slower) instead of one "
                        "transpiled template circuit with a table of input angles")
    p.add_argument("--dd", action="store_true",
                   help="real mode: enable dynamical decoupling (XpXm sequence)")
    p.add_argument("--twirling", action="store_true",
                   help="real mode: enable Pauli twirling of 2-qubit gates and measurements")
    p.add_argument("--yes", action="store_true",
                   help="real mode: submit without the interactive 'submit? [y/N]' confirmation")
    return p.parse_args()


# ---------------------------------------------------------------- data and model
def get_model_and_data(args):
    import torch
    from data import load_dataset, make_split
    from models import QuantumAutoencoder

    log("loading NSL-KDD ...")
    ds = load_dataset()
    sp = make_split(ds, N_QUBITS, seed=SEED)
    A = sp["angles"]
    qae = QuantumAutoencoder(n_qubits=N_QUBITS, n_trash=N_TRASH, reps=REPS, seed=SEED)
    if os.path.exists(WEIGHTS) and not args.retrain:
        qae.w = torch.as_tensor(np.load(WEIGHTS))
        log(f"loaded trained weights from {os.path.relpath(WEIGHTS, ROOT)}")
    else:
        log("training seed-0 QAE on normal training traffic (same as main experiment) ...")
        qae.fit(A["train"])
        np.save(WEIGHTS, qae.w.numpy())
        log(f"trained in {qae.train_time:.0f}s, weights saved to {os.path.relpath(WEIGHTS, ROOT)}")

    rng = np.random.default_rng(args.subset_seed)
    y = ds["y_test"]
    n_norm = args.n_records // 2
    n_att = args.n_records - n_norm
    i_norm = rng.choice(np.where(y == 0)[0], n_norm, replace=False)
    i_att = rng.choice(np.where(y == 1)[0], n_att, replace=False)
    test_idx = np.concatenate([i_norm, i_att])
    val_idx = rng.choice(len(A["val"]), args.n_val, replace=False)
    recs = {
        "test_idx": test_idx, "val_idx": val_idx,
        "A_test": A["test"][test_idx], "y_test": y[test_idx],
        "cat_test": ds["cat_test"][test_idx], "A_val": A["val"][val_idx],
    }
    return qae, recs


# ---------------------------------------------------------------- circuits
def build_measured_template(qae):
    """QAE circuit with trained weights bound; input angles x stay as parameters.
    Only the 4 trash qubits (the LAST 4 qubits) are measured into register 'trash'."""
    from qiskit import ClassicalRegister, QuantumCircuit
    from qsim import build_qae_circuit

    qc, xp, wp = build_qae_circuit(N_QUBITS, REPS)
    qc = qc.assign_parameters(dict(zip(wp, qae.w.numpy().tolist())))
    creg = ClassicalRegister(N_TRASH, "trash")
    mc = QuantumCircuit(*qc.qregs, creg)
    mc.compose(qc, inplace=True)
    mc.measure(list(range(N_QUBITS - N_TRASH, N_QUBITS)), creg)
    return mc, xp


def gate_report(isa):
    ops = dict(isa.count_ops())
    n2 = sum(1 for ins in isa.data if ins.operation.num_qubits == 2)
    two_q_names = sorted({ins.operation.name for ins in isa.data if ins.operation.num_qubits == 2})
    layout = isa.layout.final_index_layout() if isa.layout is not None else None
    return {
        "two_qubit_gates": n2,
        "two_qubit_gate_types": two_q_names,
        "depth": isa.depth(),
        "two_qubit_depth": isa.depth(lambda ins: ins.operation.num_qubits == 2),
        "ops": {k: int(v) for k, v in ops.items()},
        "logical_cx": LOGICAL_CX,
        "extra_two_qubit_gates_vs_logical": n2 - LOGICAL_CX,
        "approx_swaps_inserted": round(max(n2 - LOGICAL_CX, 0) / 3, 1),
        "physical_qubits": layout,
    }


# ---------------------------------------------------------------- backend
def get_backend(args):
    if args.dry_run:
        import qiskit_ibm_runtime.fake_provider as fp
        if not hasattr(fp, args.fake_backend):
            raise SystemExit(f"{args.fake_backend} not found in qiskit_ibm_runtime.fake_provider")
        return getattr(fp, args.fake_backend)(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        service = QiskitRuntimeService()          # uses the account saved earlier by the user
    except Exception as e:
        raise SystemExit("Could not load a saved IBM Quantum account. Save one first (see "
                         "docs/IBM_Hardware_Guide.md).\nDetails: " + str(e))
    if args.least_busy:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=N_QUBITS)
    else:
        backend = service.backend(args.backend)
    return backend, service


def make_sampler(args, backend):
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = args.shots
    if not args.dry_run:
        if args.dd:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
        if args.twirling:
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True
    return sampler


def fidelities_from_bitarray(ba):
    """ba: BitArray with shape (n_records,) for 4 trash bits.
    Returns P(all 4 trash bits == 0) per record (= counts['0000'] / shots)."""
    arr = ba.array                                   # (n_records, shots, n_bytes) uint8
    return (arr == 0).all(axis=-1).mean(axis=-1)


def usage_info(job):
    info = {}
    for name in ("usage", "usage_estimation"):
        try:
            v = getattr(job, name)
            v = v() if callable(v) else v
            info[name] = v
        except Exception:
            pass
    try:
        m = job.metrics()
        info["metrics_usage"] = m.get("usage")
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- metrics
def summarize(y, s_test, s_val):
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    thr = float(np.percentile(s_val, THRESH_PCT))
    pred = (s_test > thr).astype(int)
    return {"AUC": float(roc_auc_score(y, s_test)), "F1": float(f1_score(y, pred)),
            "Precision": float(precision_score(y, pred, zero_division=0)),
            "Recall": float(recall_score(y, pred)), "threshold": thr}


def main():
    args = parse_args()
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()

    log("importing Qiskit (can take a while) ...")
    from qiskit.transpiler import generate_preset_pass_manager

    qae, R = get_model_and_data(args)
    A_all = np.vstack([R["A_test"], R["A_val"]])
    n_test = len(R["A_test"])
    ideal_fid = 1 - qae.score(A_all)

    backend, service = get_backend(args)
    bname = backend.name
    log(f"backend: {bname} ({backend.num_qubits} qubits)")

    template, xp = build_measured_template(qae)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=SEED)
    log("transpiling (optimization_level=3) ...")
    t0 = time.time()
    if args.per_record_circuits:
        circs = [template.assign_parameters(dict(zip(xp, a.tolist()))) for a in A_all]
        isas = pm.run(circs)
        pubs = [(c,) for c in isas]
        reports = [gate_report(c) for c in isas]
        rep = {k: reports[0][k] for k in ("two_qubit_gate_types", "logical_cx")}
        for k in ("two_qubit_gates", "depth", "two_qubit_depth"):
            v = np.array([r[k] for r in reports])
            rep[k] = float(v.mean()); rep[k + "_min"] = int(v.min()); rep[k + "_max"] = int(v.max())
        rep["extra_two_qubit_gates_vs_logical"] = rep["two_qubit_gates"] - LOGICAL_CX
        rep["approx_swaps_inserted"] = round(max(rep["extra_two_qubit_gates_vs_logical"], 0) / 3, 1)
    else:
        isa = pm.run(template)
        # parameter order of the ISA circuit may differ; build the value table in that order
        pos = {p.name: i for i, p in enumerate(xp)}
        order = [pos[p.name] for p in isa.parameters]
        pubs = [(isa, A_all[:, order])]
        rep = gate_report(isa)
    rep["transpile_seconds"] = round(time.time() - t0, 1)
    log(f"transpiled: {rep['two_qubit_gates']} two-qubit gates {rep['two_qubit_gate_types']} "
        f"(logical CX = {LOGICAL_CX}, extra = {rep['extra_two_qubit_gates_vs_logical']}, "
        f"~{rep['approx_swaps_inserted']} SWAPs), depth {rep['depth']}, "
        f"2q-depth {rep['two_qubit_depth']}")

    n_circ, total_shots = len(A_all), len(A_all) * args.shots
    log(f"{n_circ} records x {args.shots} shots = {total_shots:,} shots in one Sampler job")
    if not args.dry_run and not args.yes:
        ans = input(f"Submit to REAL device {bname}? This uses QPU time from your plan. [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            raise SystemExit("cancelled, nothing submitted")

    sampler = make_sampler(args, backend)
    t0 = time.time()
    job = sampler.run(pubs, shots=args.shots)
    job_id = job.job_id()
    log(f"job submitted: id={job_id}; waiting for results ...")
    result = job.result()
    run_seconds = time.time() - t0
    if args.per_record_circuits:
        hw_fid = np.array([fidelities_from_bitarray(r.data.trash).item() for r in result])
    else:
        hw_fid = fidelities_from_bitarray(result[0].data.trash)
    usage = {} if args.dry_run else usage_info(job)
    log(f"done in {run_seconds:.0f}s")

    ideal_s, hw_s = 1 - ideal_fid, 1 - hw_fid
    y = R["y_test"]
    res_ideal = summarize(y, ideal_s[:n_test], ideal_s[n_test:])
    res_hw = summarize(y, hw_s[:n_test], hw_s[n_test:])
    pearson = float(np.corrcoef(ideal_fid, hw_fid)[0, 1])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{bname}{'_dryrun' if args.dry_run else ''}_{stamp}"
    summary = {
        "backend": bname, "dry_run": bool(args.dry_run), "job_id": job_id, "timestamp": stamp,
        "n_test_records": n_test, "n_val_records": len(R["A_val"]), "shots": args.shots,
        "total_shots": total_shots, "per_record_circuits": bool(args.per_record_circuits),
        "dynamical_decoupling": bool(args.dd and not args.dry_run),
        "twirling": bool(args.twirling and not args.dry_run),
        "model": {"n_qubits": N_QUBITS, "n_trash": N_TRASH, "reps": REPS, "seed": SEED},
        "transpiled": rep,
        "ideal_noiseless": res_ideal, "hardware": res_hw,
        "pearson_ideal_vs_hardware_fidelity": pearson,
        "mean_fidelity": {"ideal": float(ideal_fid.mean()), "hardware": float(hw_fid.mean())},
        "job_wall_seconds": round(run_seconds, 1), "qpu_usage": usage,
        "total_script_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT, tag + ".json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(os.path.join(OUT, tag + "_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "row_index", "label", "category", "ideal_fidelity", "hardware_fidelity",
                    "ideal_score", "hardware_score"])
        for i in range(len(A_all)):
            if i < n_test:
                row = ["test", int(R["test_idx"][i]), int(y[i]), R["cat_test"][i]]
            else:
                row = ["val", int(R["val_idx"][i - n_test]), 0, "normal"]
            w.writerow(row + [f"{ideal_fid[i]:.6f}", f"{hw_fid[i]:.6f}",
                              f"{ideal_s[i]:.6f}", f"{hw_s[i]:.6f}"])

    print("\n================ RESULTS ================")
    print(f"backend                : {bname}{' (FAKE, offline noisy simulation)' if args.dry_run else ''}")
    print(f"records                : {n_test} test ({int(y.sum())} attacks) + {len(R['A_val'])} normal validation")
    print(f"2-qubit gates          : {rep['two_qubit_gates']} {rep['two_qubit_gate_types']}  "
          f"(logical {LOGICAL_CX} CX, ~{rep['approx_swaps_inserted']} SWAPs)")
    print(f"depth / 2q-depth       : {rep['depth']} / {rep['two_qubit_depth']}")
    print(f"mean fidelity          : ideal {ideal_fid.mean():.3f}   hardware {hw_fid.mean():.3f}")
    print(f"ROC-AUC                : ideal {res_ideal['AUC']:.3f}   hardware {res_hw['AUC']:.3f}")
    print(f"F1 @ 95th pct threshold: ideal {res_ideal['F1']:.3f}   hardware {res_hw['F1']:.3f}")
    print(f"Pearson(ideal, hw fid) : {pearson:.3f}")
    if usage:
        print(f"QPU usage              : {usage}")
    print(f"saved                  : results/hardware/{tag}.json and {tag}_scores.csv")


if __name__ == "__main__":
    main()
