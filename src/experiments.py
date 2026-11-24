"""
experiments.py - Runs every experiment in the paper and saves the numbers to results/.

  E1  Main comparison (5 random seeds): QAE vs classical detectors vs proposed QCF fusion,
      on KDDTest+ and the harder KDDTest-21.
  E2  Ablation: number of qubits (4, 6, 8) x circuit depth (reps 1-3).
  E3  NISQ noise study: depolarizing gate noise + finite measurement shots.
  E4  Fusion weight sensitivity and per-attack-category detection rates.
"""
import json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, \
    precision_score, recall_score, accuracy_score
from data import load_dataset, make_split
from models import QuantumAutoencoder, Autoencoder, TinyAutoencoder, SklearnDetector, fuse_scores

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = [0, 1, 2, 3, 4]
MAIN = dict(n_qubits=8, n_trash=4, reps=3)      # main QAE configuration
THRESH_PCT = 95                                  # alarm if score > 95th percentile of normal validation scores
EVAL_SETS = {"KDDTest+": ("test", "y_test", "cat_test"), "KDDTest-21": ("test21", "y_test21", "cat_test21")}


def metrics(y, s, thr):
    pred = (s > thr).astype(int)
    return {"AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s),
            "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred)}


def run_detectors(ds, seed, cfg=MAIN, keep_models=False):
    sp = make_split(ds, cfg["n_qubits"], seed)
    P, A = sp["pca"], sp["angles"]
    k, lat = cfg["n_qubits"], cfg["n_qubits"] - cfg["n_trash"]
    dets = {
        "QAE (proposed circuit)": (QuantumAutoencoder(seed=seed, **cfg), A),
        "Classical AE": (Autoencoder(latent=lat, seed=seed), P),
        "Tiny AE": (TinyAutoencoder(latent=lat, seed=seed), P),
        "One-Class SVM": (SklearnDetector("ocsvm", seed), P),
        "Isolation Forest": (SklearnDetector("if", seed), P),
    }
    out = {}
    for name, (m, D) in dets.items():
        m.fit(D["train"])
        out[name] = {"model": m, "val": m.score(D["val"]),
                     "eval": {s: m.score(D[s]) for s in ["test", "test21"]},
                     "params": m.n_params, "time": m.train_time}
    # Proposed: Quantum-Classical score Fusion of QAE + classical AE (equal weights, fixed in advance)
    q, a = out["QAE (proposed circuit)"], out["Classical AE"]
    fv, fe = fuse_scores([q["val"], a["val"]], [q["eval"], a["eval"]])
    out["QCF fusion (proposed)"] = {"val": fv, "eval": fe, "params": q["params"] + a["params"],
                                     "time": q["time"] + a["time"]}
    # Proposed lightweight variant: QAE + Tiny AE (both tiny models, ~100 parameters in total)
    t = out["Tiny AE"]
    fv, fe = fuse_scores([q["val"], t["val"]], [q["eval"], t["eval"]])
    out["QCF-Lite fusion (proposed)"] = {"val": fv, "eval": fe, "params": q["params"] + t["params"],
                                          "time": q["time"] + t["time"]}
    # Reference only: classical AE on ALL encoded features (not a fair same-budget comparison)
    full = Autoencoder(hidden=(64, 32), latent=8, seed=seed).fit(sp["full_train"])
    out["AE on all features (reference)"] = {
        "val": full.score(sp["full_val"]),
        "eval": {"test": full.score(ds["X_test"]), "test21": full.score(ds["X_test21"])},
        "params": full.n_params, "time": full.train_time}
    return out, sp


def e1_main(ds):
    rows, cat_rows, saved = [], [], {}
    for seed in SEEDS:
        t0 = time.time()
        out, sp = run_detectors(ds, seed)
        for name, r in out.items():
            thr = np.percentile(r["val"], THRESH_PCT)
            for set_name, (key, ykey, ckey) in EVAL_SETS.items():
                s = r["eval"][key]
                row = {"seed": seed, "model": name, "dataset": set_name, "params": r["params"],
                       "train_time_s": r["time"], **metrics(ds[ykey], s, thr)}
                rows.append(row)
                if set_name == "KDDTest+":
                    pred = s > thr
                    for c in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
                        msk = ds[ckey] == c
                        cat_rows.append({"seed": seed, "model": name, "category": c,
                                         "n": int(msk.sum()), "flagged_rate": float(pred[msk].mean())})
        if seed == 0:
            saved = {f"{n}|{s}": r["eval"][s] for n, r in out.items() for s in ["test", "test21"]}
            saved.update({f"{n}|val": r["val"] for n, r in out.items()})
            curves = {"QAE": out["QAE (proposed circuit)"]["model"].loss_curve,
                      "Classical AE": out["Classical AE"]["model"].loss_curve}
            qae0 = out["QAE (proposed circuit)"]["model"]
            ae0 = out["Classical AE"]["model"]
            sp0 = sp
            expl = sp["explained_var"]
        print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "e1_main_runs.csv"), index=False)
    summ = df.groupby(["dataset", "model"]).agg(["mean", "std"]).drop(columns="seed")
    summ.to_csv(os.path.join(RES, "e1_main_summary.csv"))
    pd.DataFrame(cat_rows).groupby(["model", "category"])[["n", "flagged_rate"]].mean() \
        .to_csv(os.path.join(RES, "e4_category_rates.csv"))
    np.savez(os.path.join(RES, "seed0_scores.npz"), y_test=ds["y_test"], y_test21=ds["y_test21"],
             **{k.replace("|", "__"): v for k, v in saved.items()})
    with open(os.path.join(RES, "loss_curves.json"), "w") as f:
        json.dump(curves, f)
    return qae0, ae0, sp0, expl


def e2_ablation(ds):
    rows = []
    for n in [4, 6, 8]:
        for reps in [1, 2, 3]:
            for seed in SEEDS[:2]:
                sp = make_split(ds, n, seed)
                A = sp["angles"]
                q = QuantumAutoencoder(n_qubits=n, n_trash=n // 2, reps=reps, seed=seed).fit(A["train"])
                rows.append({"qubits": n, "reps": reps, "seed": seed, "params": q.n_params,
                             "cx_gates": q.sim.n_cx, "train_time_s": q.train_time,
                             "AUC_KDDTest+": roc_auc_score(ds["y_test"], q.score(A["test"])),
                             "AUC_KDDTest-21": roc_auc_score(ds["y_test21"], q.score(A["test21"])),
                             "final_loss": q.loss_curve[-1]})
            print(f"  ablation n={n} reps={reps} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "e2_ablation_runs.csv"), index=False)
    df.groupby(["qubits", "reps"]).agg(["mean", "std"]).drop(columns="seed") \
        .to_csv(os.path.join(RES, "e2_ablation_summary.csv"))


def e3_noise(ds, qae, ae, sp):
    """(a) Gate noise: depolarizing error after every gate (p_ry = p_cx / 10), estimated with
           8 Monte-Carlo Pauli trajectories per record on a fixed random subset.
       (b) Shot noise: noiseless circuit, fidelity estimated from a finite number of shots."""
    A, P = sp["angles"], sp["pca"]
    rows = []
    # ---- (a) gate noise on a fixed subset (300 normal validation + 700 test records) ----
    rng = np.random.default_rng(0)
    iv = rng.choice(len(A["val"]), 300, replace=False)
    it = rng.choice(len(A["test"]), 700, replace=False)
    Av, At, y_sub = A["val"][iv], A["test"][it], ds["y_test"][it]
    ae_v, ae_t = ae.score(P["val"][iv]), ae.score(P["test"][it])
    for p2 in [0.0, 0.001, 0.005, 0.01, 0.02]:
        if p2 == 0:
            sv, st = qae.score(Av), qae.score(At)
        else:
            sv = qae.noisy_score(Av, p2 / 10, p2, n_traj=8, seed=1)
            st = qae.noisy_score(At, p2 / 10, p2, n_traj=8, seed=2)
        m = metrics(y_sub, st, np.percentile(sv, THRESH_PCT))
        fv, fe = fuse_scores([sv, ae_v], [{"t": st}, {"t": ae_t}])
        mf = metrics(y_sub, fe["t"], np.percentile(fv, THRESH_PCT))
        rows.append({"study": "gate_noise", "p_cx": p2, "p_ry": p2 / 10, "shots": "exact",
                     "mean_val_fidelity": float(1 - sv.mean()),
                     "QAE_AUC": m["AUC"], "QAE_F1": m["F1"], "QCF_AUC": mf["AUC"], "QCF_F1": mf["F1"]})
        print(f"  gate noise p_cx={p2} done", flush=True)
    # ---- (b) shot noise on the full validation / test sets ----
    sv0, st0 = qae.score(A["val"]), qae.score(A["test"])
    ae_v, ae_t = ae.score(P["val"]), ae.score(P["test"])
    for shots in [None, 10000, 1000, 100, 50]:
        r1, r2 = np.random.default_rng(1), np.random.default_rng(2)
        sv = sv0 if shots is None else 1 - r1.binomial(shots, 1 - sv0) / shots
        st = st0 if shots is None else 1 - r2.binomial(shots, 1 - st0) / shots
        m = metrics(ds["y_test"], st, np.percentile(sv, THRESH_PCT))
        fv, fe = fuse_scores([sv, ae_v], [{"t": st}, {"t": ae_t}])
        mf = metrics(ds["y_test"], fe["t"], np.percentile(fv, THRESH_PCT))
        rows.append({"study": "shots", "p_cx": 0.0, "p_ry": 0.0, "shots": shots or "exact",
                     "mean_val_fidelity": float(1 - sv.mean()),
                     "QAE_AUC": m["AUC"], "QAE_F1": m["F1"], "QCF_AUC": mf["AUC"], "QCF_F1": mf["F1"]})
    print("  shot noise done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e3_noise.csv"), index=False)


def e4_fusion_weight(ds):
    s = np.load(os.path.join(RES, "seed0_scores.npz"))
    q, a = "QAE (proposed circuit)", "Classical AE"
    rows = []
    for alpha in np.linspace(0, 1, 11):
        for key, ykey, set_name in [("test", "y_test", "KDDTest+"), ("test21", "y_test21", "KDDTest-21")]:
            zq = (s[f"{q}__{key}"] - s[f"{q}__val"].mean()) / s[f"{q}__val"].std()
            za = (s[f"{a}__{key}"] - s[f"{a}__val"].mean()) / s[f"{a}__val"].std()
            rows.append({"alpha_quantum": round(alpha, 2), "dataset": set_name,
                         "AUC": roc_auc_score(ds[ykey], alpha * zq + (1 - alpha) * za)})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "e4_fusion_weight.csv"), index=False)


def main():
    import sys
    os.makedirs(RES, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "ablation":
        e2_ablation(load_dataset()); return
    t0 = time.time()
    ds = load_dataset()
    info = {"n_train_total": ds["n_train_total"], "n_train_normal": ds["n_train_normal"],
            "n_test": int(len(ds["y_test"])), "n_test_attacks": int(ds["y_test"].sum()),
            "n_test21": int(len(ds["y_test21"])), "n_test21_attacks": int(ds["y_test21"].sum()),
            "n_features_after_encoding": int(ds["X_normal_pool"].shape[1]),
            "test_categories": pd.Series(ds["cat_test"]).value_counts().to_dict(),
            "test21_categories": pd.Series(ds["cat_test21"]).value_counts().to_dict()}
    print("E1 main comparison"); qae, ae, sp, expl = e1_main(ds)
    info["pca8_explained_variance"] = expl
    print("E2 ablation"); e2_ablation(ds)
    print("E3 noise"); e3_noise(ds, qae, ae, sp)
    print("E4 fusion weight"); e4_fusion_weight(ds)
    info["total_runtime_min"] = (time.time() - t0) / 60
    with open(os.path.join(RES, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"All experiments finished in {info['total_runtime_min']:.1f} min")


if __name__ == "__main__":
    main()
