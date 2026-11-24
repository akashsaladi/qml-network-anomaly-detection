# Running the QAE anomaly detector on real IBM Quantum hardware

This guide explains how to run our trained 8-qubit quantum autoencoder (QAE) on a real IBM
quantum computer with `src/run_on_ibm_hardware.py`. First you test it offline on a "fake" IBM
device (no account). Then you run it on real hardware.

---

## 1. What is IBM Quantum Platform?

IBM Quantum Platform (<https://quantum.cloud.ibm.com>) gives cloud access to IBM's
superconducting quantum computers (devices with 100+ qubits, named like `ibm_brisbane`,
`ibm_torino` or `ibm_fez`). You send circuits from Python with the `qiskit-ibm-runtime`
package. Your job waits in a queue, runs on the chip, and the measurement counts come back.

**Free Open Plan.** IBM has a free plan with a monthly allowance of QPU time. When this guide was
written it was about **10 minutes of QPU time per month**, using job mode only.
Plans and limits change, so **check the current plan limits on the IBM site** before you start.

## 2. What the script does

1. Trains the seed-0 QAE from the main experiment (8 qubits, 4 trash qubits, 3 reps). The weights
   are saved to `results/hardware/qae_seed0_weights.npy` and reused on later runs.
2. Picks a balanced set of KDDTest+ records (half normal, half attack, fixed seed) and some normal
   validation records. The alarm threshold is the 95th percentile of the validation scores, as in
   the paper.
3. Builds the QAE circuit and measures **only the 4 trash qubits**.
   `fidelity = counts['0000'] / shots` and `anomaly score = 1 - fidelity`.
4. Transpiles for the device (`optimization_level=3`). It prints the 2-qubit gate count and
   depth. The logical circuit has **84 CX** gates. Any extra gates are SWAP routing, needed
   because the chip only links neighbouring qubits.
5. Sends **one** Sampler job with all records. It then compares the hardware scores with the
   exact noiseless scores: ROC-AUC, F1 at the threshold, and the Pearson correlation of the
   fidelities.

## 3. One-time setup

### 3.1 Install the package

```powershell
cd C:\Users\akash\Downloads\UROP
pip install qiskit-ibm-runtime
python -c "import qiskit_ibm_runtime; print(qiskit_ibm_runtime.__version__)"
```

(Tested with qiskit 2.6.2, qiskit-aer 0.18.4 and qiskit-ibm-runtime 0.52.1.)

### 3.2 Create an IBM Quantum account (IBMid)

1. Go to <https://quantum.cloud.ibm.com> and click **Create an IBMid** (or sign in).
2. Follow the steps. The free Open Plan is enough. IBM may ask for a credit card to verify your
   identity even on the free plan. Read the terms yourself.
3. When you are logged in, you should see a dashboard with an **instance** (a service
   instance on the Open Plan).

### 3.3 Create an API key

1. On the dashboard, find **API key** and click **Create** (or open
   *Manage → API keys* on IBM Cloud).
2. Give it a name and copy the key. **It is shown only once.** Keep it private. Do not put it
   in code, in git, or in a chat.

### 3.4 Save the key on your computer (once)

Run this one command in PowerShell. Replace `<YOUR_API_KEY>` with your key.
`channel="ibm_quantum_platform"` is the correct value for the installed
`qiskit-ibm-runtime` (0.4x/0.5x). The old value `"ibm_quantum"` no longer works.

```powershell
python -c "from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token='<YOUR_API_KEY>', set_as_default=True, overwrite=True)"
```

Optional: to use one specific instance, add `instance='<CRN or instance name>'`. You can copy
the CRN from the dashboard. Without it, the service finds your instances automatically.

The key is stored in `C:\Users\<you>\.qiskit\qiskit-ibm.json`. Our script **never** asks for,
prints or stores the key. It only calls `QiskitRuntimeService()`, which reads this file.

Check that it works (this lists device names and uses no QPU time):

```powershell
python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; print([b.name for b in S().backends()])"
```

Tip: clear your PowerShell history line afterwards if others use your PC
(`Clear-History`; also delete the line from
`(Get-PSReadLineOption).HistorySavePath`).

## 4. Step 1: dry run (offline, free)

The dry run uses a fake copy of a 127-qubit IBM device (`FakeBrisbane`), with its real
connectivity, gate set and noise. Qiskit Aer simulates it on your PC. No account and no
internet are needed.

```powershell
cd C:\Users\akash\Downloads\UROP
python src/run_on_ibm_hardware.py --dry-run --n-records 60 --n-val 40 --shots 1000
```

On this (slow) machine, Qiskit takes about 2 minutes to import, and training takes extra time
on the first run only. Use another fake device with `--fake-backend FakeSherbrooke`
(ECR gates), `FakeTorino` or `FakeFez` (CZ gates).

Our dry-run results are at the end of this guide (section 10).

## 5. Step 2: real hardware run

```powershell
# least busy device your account can use
python src/run_on_ibm_hardware.py --least-busy

# or a named device, with dynamical decoupling
python src/run_on_ibm_hardware.py --backend ibm_brisbane --dd
```

The script shows the gate counts and the total number of shots. It then asks
`Submit to REAL device ...? [y/N]`. Type `y` to submit (or pass `--yes` to skip the question).
It waits for the job and prints the results. The **job id** is printed too, so you can see the
job on the IBM dashboard. If the queue is long, you can stop waiting with Ctrl+C. The job keeps
running on IBM's side and its results stay on the dashboard.

Useful options (`python src/run_on_ibm_hardware.py -h` shows all of them):

| option | default | meaning |
|---|---|---|
| `--n-records` | 200 | KDDTest+ records scored (half normal, half attack) |
| `--n-val` | 100 | normal validation records for the 95th-percentile threshold |
| `--shots` | 1000 | shots per record |
| `--dd` | off | dynamical decoupling (XpXm) on idle qubits (real mode) |
| `--twirling` | off | Pauli twirling of 2-qubit gates and measurements (real mode) |
| `--per-record-circuits` | off | transpile a separate circuit per record instead of one template |
| `--retrain` | off | retrain the QAE instead of loading saved weights |

By default the circuit is transpiled **once** and every record runs on the same physical
qubits, with its own input angles (one Sampler PUB holding a table of 300 angle sets). This is
the same as running 300 separate bound circuits, but it is faster to prepare and keeps the
qubit layout the same for every record.

## 6. Reading the output

The console summary looks like this:

```
2-qubit gates          : 2xx ['ecr']  (logical 84 CX, ~nn SWAPs)
depth / 2q-depth       : ...
mean fidelity          : ideal 0.9xx   hardware 0.xxx
ROC-AUC                : ideal 0.9xx   hardware 0.xxx
F1 @ 95th pct threshold: ideal 0.xxx   hardware 0.xxx
Pearson(ideal, hw fid) : 0.xxx
QPU usage              : {...}
```

* **2-qubit gates / SWAPs**: how many entangling gates the chip really runs. Each SWAP costs
  3 two-qubit gates. More gates mean more noise.
* **mean fidelity**: noise pushes the trash qubits away from `|0000>`, so the hardware fidelity
  is lower than the ideal one. With heavy noise it falls toward 1/16 = 0.0625 (random bits).
* **ROC-AUC**: can the score still separate attacks from normal traffic? AUC does not depend on
  the threshold, so it can stay fairly high even when every fidelity goes down.
* **F1**: uses a threshold set from the hardware's own validation scores, so a uniform shift
  from noise is partly corrected.
* **Pearson**: how closely the hardware fidelities follow the ideal ones, record by record.

Files in `results/hardware/`:

* `<backend>_<timestamp>.json`: all settings, gate counts, metrics, job id and QPU usage.
  Dry runs are named `<fake-backend>_dryrun_<timestamp>.json`.
* `<backend>_<timestamp>_scores.csv`: one row per record (`set` = test/val, original row index,
  label, attack category, ideal and hardware fidelity and score).
* `qae_seed0_weights.npy`: the trained weights used.

## 7. Expected cost

QPU time grows with **circuits x shots**:

* default: (200 + 100) records x 1000 shots = **300,000 shots** in one job.
* A rough estimate is about 1 minute of QPU time, plus a few seconds of overhead per job.
  Each shot takes roughly 0.1 to 0.3 ms (circuit, readout and qubit reset), so
  300k shots is about 30 to 90 s.
  **Twirling adds overhead.** The job page and `QPU usage` (from `job.usage()`) show the
  real number. Check it after your first run, before you plan more.
* To spend less, try a small run first, for example:

```powershell
python src/run_on_ibm_hardware.py --least-busy --n-records 60 --n-val 40 --shots 1000
```

  (100 circuits x 1000 shots = 100k shots). With about 10 free minutes a month you can do a few
  full runs. Do not repeat runs you don't need.

## 8. What results to expect

* The real chip has gate errors (2-qubit error about 0.2 to 1%), readout errors (about 1 to 3%)
  and decoherence. With roughly 200+ two-qubit gates after routing, **fidelities will be
  clearly lower** than in the ideal simulation for every record, normal and attack alike.
* What matters is the *ranking*: attacks should still score higher than normal traffic. Expect
  the hardware AUC to fall below the ideal AUC. How far it falls depends on the device and the
  day's calibration.
* Compare with the paper's **noise study (E3, `results/e3_noise.csv`)**. There, depolarizing
  noise with p_cx = 0.001 to 0.02 was added to the *logical* 84-CX circuit. The real chip runs
  more 2-qubit gates (SWAPs) and also has readout error, so its result usually matches the
  upper part of that p_cx range. The dry run on the fake device is a good preview.
* `--dd` and `--twirling` sometimes help a little. Readout error lowers all fidelities by about
  the same factor, so the AUC changes less than the mean fidelity.

## 9. Troubleshooting

| problem | fix |
|---|---|
| `Could not load a saved IBM Quantum account` | Do step 3.4 again. Check `C:\Users\<you>\.qiskit\qiskit-ibm.json` exists. |
| `'channel' can only be 'ibm_cloud', or 'ibm_quantum_platform'` | Use `channel='ibm_quantum_platform'` (the old `ibm_quantum` channel was retired). |
| Warning "instance not set" | Harmless. Or save the account again with `instance='<CRN>'`. |
| `backend ... not found` | Run the "list device names" command in step 3.4 and use one of those names, or use `--least-busy`. |
| Job stays `QUEUED` for a long time | Normal on the free plan. Leave it running, or press Ctrl+C and find the job id on the dashboard later. |
| Error about usage limit / plan | Your monthly QPU time is used up. Wait for the next month or use smaller `--n-records/--shots`. |
| Batch / Session not allowed | The script uses plain job mode, which the Open Plan supports. Don't add sessions. |
| Very slow start | Importing Qiskit takes about 2 min on this PC. The first run also trains the QAE. Later runs load the saved weights. |
| Dry run is slow | Use fewer records/shots. The noisy simulation of the fake device runs on your CPU. |
| `ModuleNotFoundError: qiskit_ibm_runtime` | `pip install qiskit-ibm-runtime` |

Never paste your API key into code, issues or chats. If it leaks, delete it on the IBM site and
create a new one.

## 10. Our dry-run result (FakeBrisbane, offline)

Command: `--dry-run --n-records 60 --n-val 40 --shots 1000` (60 test records: 30 normal and
30 attack, plus 40 normal validation records, so 100,000 shots).
File: `results/hardware/fake_brisbane_dryrun_20261124_202319.json`.

| quantity | value |
|---|---|
| 2-qubit gates after transpiling | **243 ECR** (logical 84 CX, so 159 extra, about 53 SWAPs) |
| depth / 2-qubit depth | 561 / 132 |
| physical qubits used | 11, 12, 17, 29, 31, 30, 36, 32 |
| mean trash fidelity | ideal 0.774, fake-noisy 0.295 |
| ROC-AUC | ideal 0.820, fake-noisy 0.821 |
| F1 at 95th-pct threshold | ideal 0.558, fake-noisy 0.500 |
| Pearson(ideal, noisy fidelity) | 0.975 |
| run time | about 6 min total (training 195 s, noisy simulation 83 s, plus Qiskit import) |

The device noise cuts the fidelity by more than half, but the ranking of records is almost
unchanged. AUC stays the same and the correlation is 0.975. The noise mostly acts like a
uniform shrink of the fidelity. With only 60 records, AUC values carry roughly ±0.05
uncertainty. On real hardware, expect results that are similar or somewhat worse, because the
fake noise model is only an approximation (it has no crosstalk and no calibration drift).
