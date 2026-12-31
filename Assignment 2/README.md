# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

## Assignment 2 — MSc ICT / Healthcare AI

This project simulates Federated Learning (FL) for ECG heartbeat arrhythmia classification. Multiple clients train a shared 1D-CNN locally while keeping their raw ECG records on the client side. A central server aggregates model parameters using Federated Averaging (FedAvg).

## Project Goals

- Prepare ECG heartbeat time-series data for classification.
- Simulate 5 clients under IID and Non-IID data distributions.
- Train a compact 1D-CNN using FedAvg.
- Compare IID FL, Non-IID FL, and centralized training.
- Evaluate Accuracy, Macro/Weighted Precision, Recall, and F1-score.
- Inspect per-class performance, confusion matrix, and F1 across communication rounds.

## Repository Structure

```text
.
├── Assignment_Report.docx
├── federated_ecg.py
├── requirements.txt
├── README.md
├── figures/
│   ├── federated_workflow.png
│   ├── cnn_architecture.png
│   └── iid_noniid.png
├── data/
│   └── README.md
└── results/
    └── README.md
```

## Dataset

The script expects preprocessed MIT-BIH beat-level CSV files:

- `data/mitbih_train.csv`
- `data/mitbih_test.csv`

Each row should contain 187 ECG signal values followed by the integer class label `0`–`4`. Confirm the exact label mapping and file layout for your dataset before running. Do not upload private patient ECG data or large copyrighted datasets to this repository; use the dataset's official access terms and keep local data outside GitHub when needed.

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

## Run

```bash
python federated_ecg.py
```

The script runs:
1. FedAvg with IID client data
2. FedAvg with Dirichlet Non-IID client data
3. Centralized reference training

It saves round-wise metric CSV files, a final comparison CSV, and an F1-versus-round plot in `results/`.

## Main Configuration

Edit the constants near the top of `federated_ecg.py`:

- `CLIENTS = 5`
- `ROUNDS = 20`
- `LOCAL_EPOCHS = 2`
- `DIRICHLET_ALPHA = 0.3`
- `BATCH = 128`

## Figures

### Federated Workflow
![Federated workflow](figures/federated_workflow.png)

### CNN Architecture
![1D-CNN architecture](figures/cnn_architecture.png)

### IID and Non-IID Client Distribution
![IID and Non-IID](figures/iid_noniid.png)

## Privacy Note

Federated Learning keeps raw training data local in this simulation, but model updates can still leak information in some threat models. FL alone is not a complete privacy guarantee. Secure aggregation, encryption, and differential privacy are possible extensions.

## Results

No numerical performance scores are pre-filled or fabricated. Run the experiment on the selected dataset and report the generated metrics. The test set should remain held out until final evaluation.

## Reference

- McMahan, B. et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS.
- Goldberger, A. et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals*. Circulation.
- MIT-BIH Arrhythmia Database, PhysioNet: https://physionet.org/content/mitdb/
