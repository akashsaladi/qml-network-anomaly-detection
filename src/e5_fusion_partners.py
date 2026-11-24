"""
e5_fusion_partners.py - Which classical detector benefits from fusion with the quantum score?
Fuses the QAE score with every classical detector (QCF rule, alpha = 0.5) for all 5 seeds.
Writes results/e4_fusion_partners_runs.csv and results/e4_fusion_partners.csv.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import load_dataset
from models import fuse_scores
from experiments import run_detectors, SEEDS, RES

PARTNERS = {"AE": "Classical AE", "TAE": "Tiny AE", "SVM": "One-Class SVM", "IF": "Isolation Forest"}

if __name__ == "__main__":
    ds = load_dataset()
    rows = []
    for seed in SEEDS:
        out, _ = run_detectors(ds, seed)
        q = out["QAE (proposed circuit)"]
        for key, name in PARTNERS.items():
            c = out[name]
            fv, fe = fuse_scores([q["val"], c["val"]], [q["eval"], c["eval"]])
            for sk, ek, yk in [("P", "test", "y_test"), ("H", "test21", "y_test21")]:
                rows.append({"seed": seed, "partner": name, "partner_key": key, "set_key": sk,
                             "AUC_alone": roc_auc_score(ds[yk], c["eval"][ek]),
                             "AUC_QAE": roc_auc_score(ds[yk], q["eval"][ek]),
                             "AUC_fused": roc_auc_score(ds[yk], fe[ek])})
        print(f"  partners seed {seed} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "e4_fusion_partners_runs.csv"), index=False)
    g = d.groupby(["partner", "partner_key", "set_key"])[["AUC_alone", "AUC_QAE", "AUC_fused"]].mean().reset_index()
    g["gain"] = g["AUC_fused"] - g["AUC_alone"]
    g["seeds_improved"] = d.assign(i=d.AUC_fused > d.AUC_alone).groupby(["partner", "partner_key", "set_key"]).i.sum().values
    g.to_csv(os.path.join(RES, "e4_fusion_partners.csv"), index=False)
    print(g.round(4).to_string())
