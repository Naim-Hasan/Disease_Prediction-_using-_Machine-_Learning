# Disease Prediction using Machine Learning

## Student Information
- **Name:** Md. Naim Hasan
- **ID:** 2671551
- **Course:** Information and Communication Technology

## 1. Project Overview
This project implements a disease prediction/classification workflow using the Breast Cancer Wisconsin Diagnostic Dataset available through scikit-learn.

## 2. Objectives
- Preprocess a real-world medical dataset.
- Train multiple classification models.
- Compare models using standard evaluation metrics.
- Visualize class distribution, correlations, confusion matrices, and model performance.

## 3. Dataset
Dataset: Breast Cancer Wisconsin Diagnostic Dataset.

The dataset is loaded directly using:
`sklearn.datasets.load_breast_cancer`

It contains 569 samples and 30 numerical features. The target contains two classes:
- 0 = Malignant
- 1 = Benign

## 4. Preprocessing
- Checked missing values.
- Checked duplicate records.
- Separated features (X) and target (y).
- Used an 80/20 stratified train-test split.
- Applied StandardScaler to the training/testing features for Logistic Regression and SVM.
- Random Forest was trained on the original feature values because tree-based models do not require feature scaling.

## 5. Machine Learning Models
1. Logistic Regression
2. Random Forest Classifier
3. Support Vector Machine (SVM)

## 6. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 7. How to Run in Google Colab
1. Open Google Colab.
2. Upload `Disease_Prediction_using_Machine_Learning.ipynb`.
3. Run the notebook cells from top to bottom.
4. The dataset is loaded automatically; no separate dataset download is required.
5. Generated metrics and plots are saved in the `results/` folder when running locally or in the Colab working directory.

## 8. Files
- `Disease_Prediction_using_Machine_Learning.ipynb` — complete Colab/Jupyter notebook.
- `README.md` — project documentation.
- `results/` — folder for generated results and figures.

## 9. Dataset Reference
The dataset is distributed with scikit-learn as the Wisconsin Diagnostic Breast Cancer dataset. The original dataset is associated with the UCI Machine Learning Repository.
