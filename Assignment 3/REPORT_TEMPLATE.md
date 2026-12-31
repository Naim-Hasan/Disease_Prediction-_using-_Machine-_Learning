# Assignment 3 Report
## Zero-Knowledge Proofs & Oblivious Transfer in Federated Learning

### 1. Introduction
Federated Learning enables multiple clients to train a shared model while retaining their local training examples. This project adds a Schnorr-style proof check and an Oblivious Transfer demonstration to a FedAvg workflow. The experiment compares Plain FedAvg, FedAvg + ZKP, and FedAvg + ZKP + OT.

### 2. Dataset and model
The project uses the public scikit-learn Digits dataset: 8×8 grayscale images represented as 64 numerical features, with ten target classes. Features are scaled to [0,1]. A small MLP is trained on simulated client shards. The data is split into stratified train/test subsets; the test set is held out from client training.

### 3. Federated workflow
Five simulated clients train locally and return model parameter deltas. The server averages accepted updates weighted by local sample count. Plain FedAvg accepts all updates. The ZKP variants verify proof validity and apply an update-norm policy before aggregation. A deliberately oversized update is inserted in the first round to test rejection.

### 4. Zero-Knowledge Proof
A Schnorr Sigma protocol demonstrates proof of knowledge of a secret exponent corresponding to a public group element. The transcript challenge is bound to the SHA-256 digest of the client update. The implementation tests normal proof acceptance and forged proof rejection.

**Security qualification:** this proof does not prove the update's L2 norm is within a bound. The server separately checks the norm in clear. A sound zero-knowledge range/norm proof would require a commitment scheme and appropriate proof system. Toy group parameters are used for education only.

### 5. Oblivious Transfer
The OT module demonstrates 1-out-of-N selection among server-provided items using a simplified RSA-inspired construction. The receiver retrieves the selected item, while the choice is not passed as a sender API argument. The experiment logs execution time and estimated communication size. This implementation is not production-grade cryptography.

### 6. Results
Run `python main.py` and copy actual measurements from `results/comparison.csv`.

| Method | Accuracy | Macro Precision | Weighted Precision | Macro Recall | Weighted Recall | Macro F1 | Weighted F1 | Proof Gen. (s) | Verify (s) | OT (s) | Rejection Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain FedAvg | | | | | | | | N/A | N/A | N/A | |
| FedAvg + ZKP | | | | | | | | | | N/A | |
| FedAvg + ZKP + OT | | | | | | | | | | | |

### 7. Discussion
Discuss measured accuracy and Macro F1, the effect of proof checks and OT overhead, whether the malicious update was rejected, and how the learning curves change by round. Use the class reports and confusion matrices to identify error patterns.

### 8. Limitations
The project is a single-process simulation with public non-healthcare data. The Schnorr proof is not a proof of norm validity; norm screening is performed by the server. The OT construction and group parameters are educational only. Secure aggregation, differential privacy, real client communication, and formal malicious-party security are not implemented.

### 9. Conclusion
Conclude using actual experimental results. Explain the trade-off between classification performance, proof verification cost, OT overhead, and update rejection. Do not report invented results.
