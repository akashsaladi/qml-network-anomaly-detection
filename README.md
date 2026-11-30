<div align="center">

# Quantum Machine Learning-Based Anomaly Detection for Network Security

**An 8-qubit quantum autoencoder and a label-free quantum–classical score fusion for detecting network intrusions**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-2.x-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-NSL--KDD-2a78d6)](https://www.unb.ca/cic/datasets/nsl.html)
[![UROP](https://img.shields.io/badge/UROP-SRM%20University--AP-1baf7a)](https://srmap.edu.in/)

[Overview](#overview) •
[Results](#key-results) •
[How it works](#how-it-works) •
[Quick start](#quick-start) •
[Project structure](#project-structure) •
[Documentation](#documentation) •
[Team](#team)

</div>

---

## Table of contents

- [Overview](#overview)
- [Key results](#key-results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Running on real IBM quantum hardware](#running-on-real-ibm-quantum-hardware)
- [Project structure](#project-structure)
- [Output files](#output-files)
- [Documentation and deliverables](#documentation)
- [Troubleshooting](#troubleshooting)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

Networks carry huge amounts of traffic, and a few connections are attacks: floods, port scans, password guessing and privilege escalation. **Anomaly detection** learns what *normal* traffic looks like and flags anything unusual, so it can catch new attacks without needing attack labels.

This project asks: **can a small quantum circuit help detect network attacks, and does it still work on today's noisy quantum computers?**

What we built:

- **A quantum autoencoder (QAE).** It has 8 qubits and only 32 trainable parameters, and it is built in Qiskit from `RY` and `CNOT` gates. It learns to compress normal traffic; attacks compress badly, and that is the alarm signal.
- **Quantum–Classical score Fusion (QCF).** This new, label-free rule puts the quantum score and a classical autoencoder's score on the same scale and averages them.
- **A fair benchmark.** Every detector gets the same features, the same training samples and the same threshold rule. Each experiment repeats over 5 random seeds and is tested on two test sets (KDDTest+ and the harder KDDTest-21).
- **A hardware-realism study.** It covers qubit count, circuit depth, gate noise, measurement shots, and a run on IBM's calibrated model of a 127-qubit processor.
- **A verified simulator.** Our fast simulator matches Qiskit and Qiskit Aer to about `1e-15`.

> **Honest bottom line:** the quantum detector works, and fusion makes it robust to hardware noise. A classical autoencoder is still the strongest single detector, so we do **not** claim quantum advantage.

---

## Key results

NSL-KDD, mean over 5 seeds. ROC-AUC: 1.0 is perfect and 0.5 is random guessing.

| Detector | Parameters | ROC-AUC KDDTest+ | ROC-AUC KDDTest-21 | F1 KDDTest+ |
|---|---:|---:|---:|---:|
| Quantum autoencoder (QAE) | 32 | 0.896 | 0.721 | 0.450 |
| **QCF fusion (proposed)** | 1,804 | **0.948** | **0.809** | **0.725** |
| Classical autoencoder | 1,772 | 0.961 | 0.837 | 0.860 |
| Tiny autoencoder (same size as the QAE) | 76 | 0.932 | 0.809 | 0.550 |
| One-Class SVM | – | 0.846 | 0.749 | 0.845 |
| Isolation Forest | – | 0.943 | 0.776 | 0.561 |

**Highlights**

| Finding | Number |
|---|---|
| False-alarm rate of the QAE | only **1.3 %** of normal traffic |
| Effect of fusion | AUC 0.896 → **0.948**, F1 0.450 → **0.725** |
| Robustness to gate noise (error rate 0.02 per CNOT) | QAE alone drops 0.906 → 0.791; **QCF stays 0.962 → 0.938** |
| Measurement shots needed | 50–100 per record are enough |
| More qubits vs. deeper circuits | 4 / 6 / 8 qubits → 0.82 / 0.90 / 0.91 AUC; depth matters much less |
| IBM 127-qubit *Brisbane* device model | AUC 0.820 (ideal) vs **0.821** (noisy), small 60-record test |

<p align="center">
  <img src="results/figures/fig_roc.png" width="85%" alt="ROC curves on KDDTest+ and KDDTest-21"><br>
  <em>ROC curves on KDDTest+ (left) and the harder KDDTest-21 (right).</em>
</p>

<p align="center">
  <img src="results/figures/fig_noise.png" width="85%" alt="Effect of gate noise and measurement shots"><br>
  <em>Fusion (green) keeps detection quality almost constant as hardware noise grows; the quantum model alone (blue) degrades.</em>
</p>

---

## How it works

```mermaid
flowchart LR
    A["NSL-KDD record<br/>(41 fields)"] --> B["One-hot + log1p<br/>+ standardise"]
    B --> C["PCA to 8 features"]
    C --> D["Angle encoding<br/>RY(x) on 8 qubits"]
    D --> E["Trainable circuit U(θ)<br/>32 parameters"]
    E --> F["Quantum score<br/>1 − fidelity of 4 trash qubits"]
    C --> G["Classical autoencoder<br/>reconstruction error"]
    F --> H["QCF fusion<br/>average of z-scores"]
    G --> H
    H --> I{"score > threshold?"}
    I -->|yes| J["🚨 Attack"]
    I -->|no| K["✅ Normal"]
```

1. **Prepare the data.** Text fields are one-hot encoded, numbers are log-scaled and standardised, and PCA compresses each connection to **8 numbers**, one per qubit.
2. **Quantum autoencoder.** Each number becomes a rotation angle on one qubit. A trainable circuit pushes the information into 4 *latent* qubits. The other 4 *trash* qubits should return to `|0000⟩` for normal traffic.
3. **Anomaly score.** The score is `1 − P(trash qubits = 0000)`. Normal traffic scores near 0, and attacks score higher.
4. **QCF fusion.** Each score is converted to a z-score using normal validation traffic, and the two are averaged. No attack labels are used.
5. **Alarm.** The threshold is the 95th percentile of scores on normal validation traffic, the same rule for every model.

<p align="center">
  <img src="results/qae_circuit.png" width="85%" alt="Quantum autoencoder circuit"><br>
  <em>Quantum autoencoder circuit drawn by Qiskit (4-qubit view for readability; experiments use 8 qubits).</em>
</p>

---

## Quick start

### Prerequisites

- **Python 3.10 or newer** ([download](https://www.python.org/downloads/))
- About **1 GB** of free disk space
- No GPU and no quantum computer are needed; everything runs on a normal laptop CPU.

### 1. Clone the repository

```bash
git clone https://github.com/akashsaladi/qml-network-anomaly-detection.git
cd qml-network-anomaly-detection
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

The NSL-KDD files are not stored in the repo. Download them into `data/`:

**Windows (PowerShell)**
```powershell
foreach ($f in "KDDTrain+.txt","KDDTest+.txt","KDDTest-21.txt") { Invoke-WebRequest "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$f" -OutFile "data/$f" }
```

**macOS / Linux**
```bash
for f in KDDTrain+.txt KDDTest+.txt KDDTest-21.txt; do curl -L -o "data/$f" "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$f"; done
```

### 4. Run everything

```bash
python src/run_all.py
```

This runs every step in order:
1. Checks that our simulator matches Qiskit.
2. Runs all the experiments.
3. Redraws every figure and table.

It takes about **45–60 minutes** on a laptop and writes everything to `results/`.

> **Short on time?** `python src/run_all.py --quick` skips the experiments. It only verifies the simulator and redraws the figures from the saved results, in a few minutes.

---

## Usage

Each script can also be run on its own:

| Command | What it does | Time |
|---|---|---|
| `python src/verify_qiskit.py` | Proves the fast simulator gives the same answers as Qiskit and Qiskit Aer | ~3 min |
| `python src/experiments.py` | Main comparison (5 seeds), qubit/depth ablation, noise study, fusion weight | ~30–45 min |
| `python src/e5_fusion_partners.py` | Fuses the QAE with every classical detector | ~10 min |
| `python src/figures.py` | Redraws all figures and tables from `results/*.csv` | ~1 min |
| `python src/run_on_ibm_hardware.py --dry-run` | Runs the trained circuit on IBM's offline device model | ~5 min |

**Changing settings.** Main options are near the top of `src/experiments.py`:

```python
SEEDS = [0, 1, 2, 3, 4]                        # random seeds
MAIN = dict(n_qubits=8, n_trash=4, reps=3)     # qubits, trash qubits, circuit depth
THRESH_PCT = 95                                # alarm threshold percentile
```

---

## Running on real IBM quantum hardware

The trained circuit can run on a real IBM quantum computer through the free **IBM Quantum Platform Open Plan**.

```bash
# 1) Test offline first (no account needed)
python src/run_on_ibm_hardware.py --dry-run

# 2) Real hardware (after saving your IBM account once, see the guide)
python src/run_on_ibm_hardware.py --least-busy --n-records 200 --shots 1000
```

Step-by-step instructions (creating the account, saving your API key safely, cost and troubleshooting) are in **[`docs/IBM_Hardware_Guide.md`](docs/IBM_Hardware_Guide.md)**. Never commit your API key to the repo.

---

## Project structure

```
qml-network-anomaly-detection/
├── README.md                    ← you are here
├── requirements.txt             ← Python packages
├── data/
│   └── README.md                ← how to download NSL-KDD (dataset not stored in the repo)
├── src/                         ← all source code
│   ├── data.py                  ← load, clean, one-hot, log, scale, PCA, angle encoding
│   ├── qsim.py                  ← Qiskit circuit + fast verified simulator (with noise)
│   ├── models.py                ← QAE, Classical AE, Tiny AE, OC-SVM, Isolation Forest, QCF
│   ├── experiments.py           ← experiments: comparison, ablation, noise, fusion weight
│   ├── e5_fusion_partners.py    ← QAE fused with every classical detector
│   ├── figures.py               ← all figures and tables
│   ├── verify_qiskit.py         ← simulator vs Qiskit / Qiskit Aer check
│   ├── run_on_ibm_hardware.py   ← IBM Quantum (or offline --dry-run)
│   └── run_all.py               ← runs everything in order
├── results/                     ← all outputs (CSV, JSON, figures)
│   ├── figures/                 ← every chart as PNG and PDF
│   └── hardware/                ← trained weights + IBM device-model run
├── docs/                        ← presentation material and guides (PDF + LaTeX source)
└── deliverables/                ← final PDFs for submission and presentation
```

---

## Output files

| File | What it contains |
|---|---|
| `results/e1_main_summary.csv` | Main comparison: every metric, mean and std over 5 seeds |
| `results/e2_ablation_summary.csv` | Effect of qubit count and circuit depth |
| `results/e3_noise.csv` | Gate-noise and measurement-shot study |
| `results/e4_category_rates.csv` | Detection rate per attack family (DoS, Probe, R2L, U2R) |
| `results/e4_fusion_partners.csv` | QAE fused with each classical detector |
| `results/verification.json` | Simulator vs Qiskit differences (about 1e-15) |
| `results/hardware/*.json` | IBM device-model run: transpiled gate counts, AUC, F1 |
| `results/figures/` | All charts (ROC, noise, ablation, score histogram, …) |

---

<a id="documentation"></a>
## Documentation and deliverables

| Document | Who it is for |
|---|---|
| [`deliverables/UROP_2023_24187_4_Report.pdf`](deliverables/UROP_2023_24187_4_Report.pdf) | Final UROP report (official SRM AP template) |
| [`deliverables/3_Presentation_Deck.pdf`](deliverables/3_Presentation_Deck.pdf) | Final presentation, 17 slides (redesigned deck with SRM AP branding) |
| [`deliverables/3_Presentation_Deck.pptx`](deliverables/3_Presentation_Deck.pptx) | Same deck as PowerPoint, for offline presenting |
| [`deliverables/3_Presentation_Deck.html`](deliverables/3_Presentation_Deck.html) | Same deck as a web page (download and open in a browser) |
| [`deliverables/4_Presentation_Script.pdf`](deliverables/4_Presentation_Script.pdf) | Who says what on each slide |
| [`deliverables/5_Project_Guide.pdf`](deliverables/5_Project_Guide.pdf) | Short guide: key ideas, results and likely questions with answers |
| [`deliverables/6_Complete_Handbook.pdf`](deliverables/6_Complete_Handbook.pdf) | 76-page handbook: networking → ML → quantum computing → our code. **Start here if you are new.** |
| [`deliverables/7_IBM_Hardware_Guide.md`](deliverables/7_IBM_Hardware_Guide.md) | Running on real IBM quantum hardware |
| [`deliverables/8_Fast_Track_Guide.pdf`](deliverables/8_Fast_Track_Guide.pdf) | 7-page fast-track summary: dataset, method, results, how to run, and Q&A practice |

The LaTeX sources of the presentation script and guides are in `docs/`. To rebuild them (needs MiKTeX or TeX Live):

```bash
cd docs
latexmk -pdf Presentation_Script.tex
latexmk -pdf Project_Guide.tex
latexmk -pdf Fast_Track_Guide.tex
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: data/KDDTrain+.txt` | Download the dataset (Quick start, step 3). |
| Experiments are very slow | Close other heavy apps, plug in the charger and use the *Best performance* power mode. Or run `python src/run_all.py --quick`. |
| `import qiskit` takes 1–2 minutes | Normal on some Windows machines; it only happens at start-up. |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again inside the same Python environment. |
| LaTeX: `File 'xyz.sty' not found` | Install the missing package (MiKTeX: `miktex packages install xyz`). |

---

## Team

| Name | Role | GitHub |
|---|---|---|
| **Harsha Siva Akash Saladi** | B.Tech CSE, SRM University–AP | [@akashsaladi](https://github.com/akashsaladi) |
| **Devi Sree Honne** | B.Tech CSE, SRM University–AP | [@devhonne](https://github.com/devhonne) |
| **Tanishka Korupalli** | B.Tech CSE, SRM University–AP | – |

**Project guide:** Dr. Mohammad Abdussami, Department of Computer Science and Engineering, SRM University–AP
**Project ID:** UROP_2023_24187_4 (Undergraduate Research Opportunities Programme)

---

## Acknowledgements

- **Dr. Mohammad Abdussami** for guiding the project.
- **Dr. Varsha Sambhaje**, Quantum Technology Institute (QuTI), SRM University–AP, for her guidance on quantum computing and quantum machine learning.
- **SRM University–AP** for the UROP opportunity.
- **NSL-KDD** by M. Tavallaee *et al.*, Canadian Institute for Cybersecurity.
- Built with [Qiskit](https://www.ibm.com/quantum/qiskit), [PyTorch](https://pytorch.org/) and [scikit-learn](https://scikit-learn.org/).

---

## License

No open-source license has been chosen yet, so all rights are reserved by the authors. Please contact the team before reusing the code or results.
