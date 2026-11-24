"""
figures.py - Builds every figure and LaTeX table used in the paper/report from results/*.csv.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")

# fixed colour per model (colour-blind-safe categorical order)
COL = {"QAE (proposed circuit)": "#2a78d6", "Classical AE": "#eb6834", "QCF fusion (proposed)": "#1baf7a",
       "Tiny AE": "#eda100", "One-Class SVM": "#e87ba4", "Isolation Forest": "#008300",
       "QCF-Lite fusion (proposed)": "#e34948", "AE on all features (reference)": "#6250d6"}
SHORT = {"QAE (proposed circuit)": "QAE", "Classical AE": "Classical AE", "QCF fusion (proposed)": "QCF (ours)", "QCF-Lite fusion (proposed)": "QCF-Lite (ours)",
         "Tiny AE": "Tiny AE", "One-Class SVM": "OC-SVM", "Isolation Forest": "Isolation Forest",
         "AE on all features (reference)": "AE-all-features (ref.)"}
ORDER = list(SHORT)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


def fig_roc():
    s = np.load(os.path.join(RES, "seed0_scores.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1))
    for ax, key, ykey, title in [(axes[0], "test", "y_test", "KDDTest+"),
                                 (axes[1], "test21", "y_test21", "KDDTest-21")]:
        for m in ["QCF fusion (proposed)", "QCF-Lite fusion (proposed)", "QAE (proposed circuit)", "Classical AE",
                  "One-Class SVM", "Isolation Forest"]:
            fpr, tpr, _ = roc_curve(s[ykey], s[f"{m}__{key}"])
            ax.plot(fpr, tpr, color=COL[m], lw=2 if "QCF" in m else 1.4, label=SHORT[m])
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
        ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(loc="lower right", fontsize=7.5)
    save(fig, "fig_roc")


def fig_hist():
    s = np.load(os.path.join(RES, "seed0_scores.npz"))
    sc, y = s["QAE (proposed circuit)__test"], s["y_test"]
    thr = np.percentile(s["QAE (proposed circuit)__val"], 95)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bins = np.linspace(0, sc.max(), 50)
    ax.hist(sc[y == 0], bins=bins, color="#2a78d6", alpha=0.75, label="Normal", density=True)
    ax.hist(sc[y == 1], bins=bins, color="#eb6834", alpha=0.65, label="Attack", density=True)
    ax.axvline(thr, color=INK, lw=1, ls="--")
    ax.text(thr, ax.get_ylim()[1] * 0.92, " threshold", fontsize=7.5, color=INK)
    ax.set(xlabel="QAE anomaly score  (1 - trash-qubit fidelity)", ylabel="Density")
    ax.legend(fontsize=7.5)
    save(fig, "fig_score_hist")


def fig_loss():
    c = json.load(open(os.path.join(RES, "loss_curves.json")))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    axes[0].plot(range(1, len(c["QAE"]) + 1), c["QAE"], color=COL["QAE (proposed circuit)"], lw=2)
    axes[0].set(title="QAE training cost", xlabel="Epoch", ylabel="1 - mean fidelity")
    axes[1].plot(range(1, len(c["Classical AE"]) + 1), c["Classical AE"], color=COL["Classical AE"], lw=2)
    axes[1].set(title="Classical AE training loss", xlabel="Epoch", ylabel="MSE")
    save(fig, "fig_loss")


def fig_ablation():
    d = pd.read_csv(os.path.join(RES, "e2_ablation_runs.csv"))
    g = d.groupby(["qubits", "reps"])["AUC_KDDTest+"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for n, c in zip([4, 6, 8], ["#2a78d6", "#eb6834", "#1baf7a"]):
        r = g[g.qubits == n]
        ax.errorbar(r.reps, r["mean"], yerr=r["std"], color=c, lw=2, marker="o", ms=5, capsize=3,
                    label=f"{n} qubits")
    ax.set(xlabel="Circuit depth (RealAmplitudes reps)", ylabel="ROC-AUC on KDDTest+", xticks=[1, 2, 3])
    ax.legend(fontsize=7.5)
    save(fig, "fig_ablation")


def fig_noise():
    d = pd.read_csv(os.path.join(RES, "e3_noise.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    g = d[d.study == "gate_noise"]
    for col, m, mk in [("QAE_AUC", "QAE (proposed circuit)", "o"), ("QCF_AUC", "QCF fusion (proposed)", "s")]:
        axes[0].plot(g.p_cx, g[col], color=COL[m], lw=2, marker=mk, ms=5, label=SHORT[m])
    axes[0].set_xscale("symlog", linthresh=1e-3)
    axes[0].set(title="(a) Depolarizing gate noise", xlabel=r"CX error rate $p_{\mathrm{CX}}$  ($p_{R_Y}=p_{\mathrm{CX}}/10$)",
                ylabel="ROC-AUC")
    axes[0].legend(fontsize=7.5)
    sh = d[d.study == "shots"].copy()
    lab = ["exact" if str(x) == "exact" else str(int(float(x))) for x in sh.shots]
    xs = np.arange(len(sh))
    for col, m, mk in [("QAE_AUC", "QAE (proposed circuit)", "o"), ("QCF_AUC", "QCF fusion (proposed)", "s")]:
        axes[1].plot(xs, sh[col], color=COL[m], lw=2, marker=mk, ms=5, label=SHORT[m])
    axes[1].set(title="(b) Finite measurement shots", xticks=xs, xticklabels=lab, xlabel="Shots per record", ylabel="ROC-AUC")
    save(fig, "fig_noise")


def fig_partners():
    f = os.path.join(RES, "e4_fusion_partners.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    order = ["Classical AE", "Tiny AE", "One-Class SVM", "Isolation Forest"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=False)
    for ax, sk, title in [(axes[0], "P", "KDDTest+"), (axes[1], "H", "KDDTest-21")]:
        r = d[d.set_key == sk].set_index("partner").loc[order]
        x = np.arange(len(order)); w = 0.38
        ax.bar(x - w / 2, r.AUC_alone, w - 0.04, color="#9a9890", label="Classical alone")
        ax.bar(x + w / 2, r.AUC_fused, w - 0.04, color=COL["QCF fusion (proposed)"], label="+ QAE (QCF rule)")
        ax.axhline(r.AUC_QAE.iloc[0], color=COL["QAE (proposed circuit)"], lw=1.2, ls="--")
        ax.text(-0.45, r.AUC_QAE.iloc[0] + 0.004, "QAE alone", va="bottom", ha="left", fontsize=7, color=COL["QAE (proposed circuit)"])
        lo = min(r.AUC_alone.min(), r.AUC_fused.min(), r.AUC_QAE.iloc[0]) - 0.05
        ax.set(title=title, xticks=x, xticklabels=["AE", "Tiny AE", "OC-SVM", "IForest"], ylim=(max(0.4, lo), 1.0), ylabel="ROC-AUC")
    axes[0].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fig_partners")


def fig_category():
    d = pd.read_csv(os.path.join(RES, "e4_category_rates.csv"))
    cats = ["DoS", "Probe", "R2L", "U2R"]
    models = ["QAE (proposed circuit)", "Tiny AE", "Classical AE", "QCF-Lite fusion (proposed)", "QCF fusion (proposed)"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.16
    for i, m in enumerate(models):
        vals = [d[(d.model == m) & (d.category == c)].flagged_rate.values[0] for c in cats]
        ax.bar(np.arange(4) + (i - 2) * w, vals, width=w - 0.03, color=COL[m], label=SHORT[m])
    ax.set(xticks=range(4), xticklabels=cats, ylabel="Detection rate (recall)", ylim=(0, 1))
    ax.legend(fontsize=7.5)
    save(fig, "fig_category")


def fig_fusion_weight():
    d = pd.read_csv(os.path.join(RES, "e4_fusion_weight.csv"))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for ds, c in [("KDDTest+", "#2a78d6"), ("KDDTest-21", "#eb6834")]:
        r = d[d.dataset == ds]
        ax.plot(r.alpha_quantum, r.AUC, color=c, lw=2, marker="o", ms=4, label=ds)
    ax.set(xlabel=r"Quantum weight $\alpha$ (0: AE only, 1: QAE only)", ylabel="ROC-AUC")
    ax.legend(fontsize=7.5)
    save(fig, "fig_fusion_weight")


def _ms(r, c, d=3):
    return f"\\pmval{{{r[c].mean():.{d}f}}}{{{r[c].std():.{d}f}}}"


def tables():
    """Write LaTeX tables and number macros straight from the CSV files (no hand-copied numbers)."""
    d = pd.read_csv(os.path.join(RES, "e1_main_runs.csv"))
    best_order = ["QAE (proposed circuit)", "QCF fusion (proposed)", "QCF-Lite fusion (proposed)", "Classical AE",
                  "Tiny AE", "One-Class SVM", "Isolation Forest", "AE on all features (reference)"]
    for ds, fname in [("KDDTest+", "table_testplus.tex"), ("KDDTest-21", "table_test21.tex")]:
        lines = []
        for m in best_order:
            if m == "AE on all features (reference)":
                lines.append("\\midrule")
            r = d[(d.dataset == ds) & (d.model == m)]
            cells = [_ms(r, c) for c in ["AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1"]]
            lines.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")
        open(os.path.join(RES, fname), "w").write("\n".join(lines))
    p = d[d.dataset == "KDDTest+"].groupby("model")[["params", "train_time_s"]].agg(["mean", "std"])
    lines = []
    for m in best_order:
        lines.append(f"{SHORT[m]} & {int(p.loc[m, ('params', 'mean')])} & {p.loc[m, ('train_time_s', 'mean')]:.1f} \\\\")
    open(os.path.join(RES, "table_cost.tex"), "w").write("\n".join(lines))
    cat = pd.read_csv(os.path.join(RES, "e4_category_rates.csv"))
    lines = []
    for m in best_order:
        r = cat[cat.model == m].set_index("category").flagged_rate
        lines.append(f"{SHORT[m]} & " + " & ".join(f"{r[k]:.3f}" for k in ["Normal", "DoS", "Probe", "R2L", "U2R"]) + " \\\\")
    open(os.path.join(RES, "table_category.tex"), "w").write("\n".join(lines))
    ab = pd.read_csv(os.path.join(RES, "e2_ablation_runs.csv"))
    g = ab.groupby(["qubits", "reps"]).agg(["mean", "std"])
    lines = []
    for (n, L), r in g.iterrows():
        lines.append(f"{n} & {L} & {int(r[('params', 'mean')])} & {int(r[('cx_gates', 'mean')])} & "
                     f"\\pmval{{{r[('AUC_KDDTest+', 'mean')]:.3f}}}{{{r[('AUC_KDDTest+', 'std')]:.3f}}} & "
                     f"\\pmval{{{r[('AUC_KDDTest-21', 'mean')]:.3f}}}{{{r[('AUC_KDDTest-21', 'std')]:.3f}}} & "
                     f"{r[('final_loss', 'mean')]:.3f} \\\\")
    open(os.path.join(RES, "table_ablation.tex"), "w").write("\n".join(lines))
    nz = pd.read_csv(os.path.join(RES, "e3_noise.csv"))
    lines = []
    for _, r in nz.iterrows():
        cond = (f"$p_{{\\mathrm{{CX}}}}={r.p_cx:g}$" if r.study == "gate_noise" else
                ("exact" if str(r.shots) == "exact" else f"{int(float(r.shots))} shots"))
        lines.append(f"{'Gate noise' if r.study == 'gate_noise' else 'Shot noise'} & {cond} & {r.QAE_AUC:.3f} & {r.QAE_F1:.3f} & {r.QCF_AUC:.3f} & {r.QCF_F1:.3f} \\\\")
    open(os.path.join(RES, "table_noise.tex"), "w").write("\n".join(lines))

    # ---- number macros used in the text ----
    def mean(m, ds, c):
        return d[(d.dataset == ds) & (d.model == m)][c].mean()
    def std(m, ds, c):
        return d[(d.dataset == ds) & (d.model == m)][c].std()
    mac = {}
    for key, m in [("QAE", "QAE (proposed circuit)"), ("QCF", "QCF fusion (proposed)"), ("QCFL", "QCF-Lite fusion (proposed)"),
                   ("AE", "Classical AE"), ("TAE", "Tiny AE"), ("SVM", "One-Class SVM"), ("IF", "Isolation Forest"),
                   ("AEALL", "AE on all features (reference)")]:
        for dk, ds in [("P", "KDDTest+"), ("H", "KDDTest-21")]:
            for c, ck in [("AUC", "Auc"), ("F1", "Fone"), ("Precision", "Prec"), ("Recall", "Rec"), ("Accuracy", "Acc")]:
                mac[f"{key}{ck}{dk}"] = f"{mean(m, ds, c):.3f}"
            mac[f"{key}AucSd{dk}"] = f"{std(m, ds, 'AUC'):.3f}"
    cr = cat.set_index(["model", "category"]).flagged_rate
    mac["QAEFpr"] = f"{100 * cr[('QAE (proposed circuit)', 'Normal')]:.1f}"
    mac["AEFpr"] = f"{100 * cr[('Classical AE', 'Normal')]:.1f}"
    mac["QCFFpr"] = f"{100 * cr[('QCF fusion (proposed)', 'Normal')]:.1f}"
    fw = pd.read_csv(os.path.join(RES, "e4_fusion_weight.csv")) if os.path.exists(os.path.join(RES, "e4_fusion_weight.csv")) else None
    ext = pd.read_csv(os.path.join(RES, "e4_fusion_partners.csv")) if os.path.exists(os.path.join(RES, "e4_fusion_partners.csv")) else None
    if ext is not None:
        for _, r in ext.iterrows():
            mac[f"FP{r.partner_key}{r.set_key}Alone"] = f"{r.AUC_alone:.3f}"
            mac[f"FP{r.partner_key}{r.set_key}Fused"] = f"{r.AUC_fused:.3f}"
    g8 = g.loc[(8, 3)]
    mac["AblBest"] = f"{g[('AUC_KDDTest+', 'mean')].max():.3f}"
    for n in [4, 6, 8]:
        mac[f"AblN{'ABC'[[4,6,8].index(n)]}"] = f"{g.loc[n][('AUC_KDDTest+', 'mean')].max():.3f}"
    gn = nz[nz.study == "gate_noise"].set_index("p_cx")
    for p, k in [(0.0, "Zero"), (0.001, "Milli"), (0.005, "Five"), (0.01, "Ten"), (0.02, "Twenty")]:
        mac[f"Noise{k}QAE"] = f"{gn.loc[p, 'QAE_AUC']:.3f}"
        mac[f"Noise{k}QCF"] = f"{gn.loc[p, 'QCF_AUC']:.3f}"
        mac[f"Noise{k}Fid"] = f"{gn.loc[p, 'mean_val_fidelity']:.3f}"
    sh = nz[nz.study == "shots"].copy(); sh["shots"] = sh["shots"].astype(str)
    sh = sh.set_index("shots")
    for s_, k in [("exact", "Exact"), ("10000", "Tenk"), ("1000", "Onek"), ("100", "Hundred"), ("50", "Fifty")]:
        mac[f"Shots{k}QAE"] = f"{sh.loc[s_, 'QAE_AUC']:.3f}"
    info = json.load(open(os.path.join(RES, "verification.json")))
    with open(os.path.join(RES, "numbers.tex"), "w") as f:
        f.write("% generated by src/figures.py - do not edit by hand\n")
        for k, v in mac.items():
            f.write("\\newcommand{\\" + k + "}{" + v + "}\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    for f in [fig_roc, fig_hist, fig_loss, fig_ablation, fig_noise, fig_category, fig_fusion_weight, fig_partners, tables]:
        f()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
