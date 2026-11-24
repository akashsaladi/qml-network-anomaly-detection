# Quantum Machine Learning-Based Anomaly Detection for Network Security

UROP project UROP_2023_24187_4, SRM University–AP
Team: Harsha Siva Akash Saladi, Devi Sree Honne, Tanishka Korupalli. Guide: Dr. Mohammad Abdussami

This project detects network attacks with an 8-qubit **quantum autoencoder (QAE)** built in Qiskit. The QAE is trained only on normal NSL-KDD traffic. We compare it fairly against classical detectors, and we propose **Quantum–Classical score Fusion (QCF)**: a label-free way to combine the quantum and classical anomaly scores.

## Headline results (NSL-KDD, mean of 5 seeds)

| Detector | ROC-AUC KDDTest+ | ROC-AUC KDDTest-21 | F1 KDDTest+ |
|---|---|---|---|
| QAE (8 qubits, 32 parameters) | 0.896 | 0.721 | 0.450 |
| **QCF fusion (proposed)** | **0.948** | **0.809** | **0.725** |
| Classical autoencoder (1,772 parameters) | 0.961 | 0.837 | 0.860 |
| Tiny autoencoder (76 parameters) | 0.932 | 0.809 | 0.550 |
| One-Class SVM | 0.846 | 0.749 | 0.845 |
| Isolation Forest | 0.943 | 0.776 | 0.561 |

- **The QAE works:** it reaches ROC-AUC 0.896 with only 32 parameters, and its false-alarm rate is 1.3%.
- **No quantum advantage:** the classical autoencoder is still the strongest single detector.
- **Fusion makes the quantum detector robust to noise:** with depolarizing gate noise up to p_CX = 0.02, the QAE alone drops from 0.906 to 0.791 AUC. QCF only moves from 0.962 to 0.938.
- **Few measurement shots needed:** 50–100 shots per record are enough.
- **Calibrated IBM device model:** on a model of IBM's 127-qubit Brisbane processor, AUC was 0.820 ideal vs 0.821 noisy, on a small 60-record test.

## Repository structure

```
├── README.md                  ← this file
├── requirements.txt           ← Python packages
├── data/                      ← NSL-KDD goes here (download command below)
├── src/
│   ├── data.py                ← load, clean, one-hot, log, scale, PCA, angle encoding
│   ├── qsim.py                ← Qiskit QAE circuit + fast verified simulator (with noise)
│   ├── models.py              ← QAE, Classical AE, Tiny AE, OC-SVM, Isolation Forest, QCF fusion
│   ├── experiments.py         ← experiments E1–E4 (comparison, ablation, noise, fusion weight)
│   ├── e5_fusion_partners.py  ← fusion of the QAE with every classical detector
│   ├── figures.py             ← all figures and tables
│   ├── verify_qiskit.py       ← proves the simulator matches Qiskit / Qiskit Aer
│   ├── run_on_ibm_hardware.py ← runs the trained circuit on IBM Quantum (or --dry-run offline)
│   └── run_all.py             ← runs everything
├── results/                   ← CSV results, figures/, verification.json, hardware/ dry-run
└── docs/
    ├── Slides.pdf             ← final presentation (17 slides)
    ├── Presentation_Script.pdf← who says what, slide by slide
    ├── Project_Guide.pdf      ← short team guide + likely questions with answers
    ├── Handbook.pdf           ← 76-page zero-to-expert handbook (networking → ML → quantum → our code)
    └── IBM_Hardware_Guide.md  ← how to run on real IBM Quantum hardware
```

## How to run (Windows PowerShell)

1. Install Python 3.10 or newer. Then install the packages:

   ```powershell
   pip install -r requirements.txt
   ```

2. Download NSL-KDD into `data/`:

   ```powershell
   foreach ($f in "KDDTrain+.txt","KDDTest+.txt","KDDTest-21.txt") { Invoke-WebRequest "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$f" -OutFile "data/$f" }
   ```

3. Run everything (about 45–60 minutes on a laptop CPU):

   ```powershell
   python src/run_all.py
   ```

   To only verify the simulator and redraw the figures from the saved results:

   ```powershell
   python src/run_all.py --quick
   ```

4. Optional: run the trained circuit offline on IBM's device model. See `docs/IBM_Hardware_Guide.md` for real hardware.

   ```powershell
   python src/run_on_ibm_hardware.py --dry-run
   ```

5. Rebuild the presentation PDFs (needs MiKTeX or TeX Live):

   ```powershell
   cd docs; latexmk -pdf Slides.tex; latexmk -pdf Presentation_Script.tex; latexmk -pdf Project_Guide.tex; cd ..
   ```

## Key result files

| File | Content |
|---|---|
| `results/verification.json` | Simulator vs Qiskit differences (~1e-15) |
| `results/e1_main_summary.csv` | Main comparison, mean/std over 5 seeds |
| `results/e2_ablation_summary.csv` | Qubits × depth ablation |
| `results/e3_noise.csv` | Gate-noise and shot-noise study |
| `results/e4_category_rates.csv` | Detection rate per attack family |
| `results/e4_fusion_partners.csv` | QAE fused with each classical detector |
| `results/figures/` | All figures (PNG and PDF) |

## Note on the simulator

The circuits are built in Qiskit. Training uses a batched PyTorch simulator that executes the same Qiskit gate list, because Qiskit's own training loop is too slow for thousands of samples. `verify_qiskit.py` shows the results match Qiskit `Statevector` and Qiskit Aer (noisy) to floating-point precision.
