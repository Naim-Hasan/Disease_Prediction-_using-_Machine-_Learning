# Assignment 3 — Zero-Knowledge Proofs & Oblivious Transfer in Federated Learning

## Project overview
A runnable, reproducible Python prototype integrating a Schnorr-style Sigma proof and a 1-out-of-N RSA Oblivious Transfer (OT) demonstration into a multi-client FedAvg loop.

**Comparisons**
1. Plain FedAvg
2. FedAvg + ZKP verification and update-norm screening
3. FedAvg + ZKP + OT selection of an aggregation-mask item

**Dataset:** scikit-learn Digits (1797 samples, 64 numeric features, 10 classes). This is a small public classification benchmark, not clinical ECG. Assignment 3 permits a new dataset/model; this project emphasizes the cryptographic integration and reproducible evaluation.

## Architecture
- Server partitions training data into five simulated client shards.
- Each client trains a small MLP locally and returns a model delta.
- FedAvg aggregates accepted deltas weighted by client sample count.
- In ZKP configurations, each update is hashed into a context digest and a client proves knowledge of its Schnorr secret with a challenge bound to that digest.
- Server also applies an explicit L2 update norm policy (`norm_bound`). A deliberately oversized first-round update tests rejection.
- In ZKP+OT, receiver selects one among three server-provided aggregation mask labels using a 1-out-of-N OT function. The receiver obtains the chosen item; choice is not passed to sender API. OT runtime and approximate byte overhead are logged.

## Security assumptions and honesty about limitations
- **Schnorr proof:** proves knowledge of a discrete-log secret tied to the update digest context. It does not prove the numerical norm bound of arbitrary neural-network weights. Norm screening is a separate server-side rule, not a zero-knowledge norm proof.
- **Toy group parameters:** the finite group is educational, not production-grade. Do not use it for real security.
- **OT:** textbook RSA-inspired educational construction with small keys; it demonstrates the protocol flow but is not reviewed, hardened, or suitable for real private data.
- **Simulation:** clients run in one process; there is no secure aggregation, differential privacy, encrypted network transport, or hospital deployment.
- Update digest is integrity-oriented and not hiding: model updates are not concealed from the simulation server. A production system would need secure aggregation and carefully designed commitments/proofs.

## Installation and execution
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

All output is saved to `results/`.

## Outputs
- `comparison.csv` — all final classification and cryptographic metrics
- `accuracy_rounds.png` — test accuracy across communication rounds
- `performance_comparison.png` — Accuracy, Macro F1, Weighted F1 comparison
- `round_metrics_*.csv` — metrics per round
- `confusion_*.npy` — confusion matrices
- `class_report_*.txt` — per-class precision, recall, F1

## Evaluation
Accuracy, Macro/Weighted Precision, Recall, F1, proof generation and verification time, OT time/estimated bytes, attempted/accepted/rejected updates, and invalid-update rejection rate are reported. **Run the code before writing numeric claims**; copy real values from `results/comparison.csv`.

## GitHub upload
Commit `main.py`, `README.md`, `requirements.txt`, `REPORT_TEMPLATE.md`, and generated `results/` files. Do not commit virtual environments or confidential health data.
