# Credit Card Fraud Detection

## Overview
This project builds a machine learning system to detect fraudulent credit card transactions in a highly imbalanced dataset (~0.17% fraud).

## Dataset
- European credit card transactions
- 285,000+ records
- Target: `Class` (0 = Legit, 1 = Fraud)
- Dataset not included due to license restrictions

## Approach
- Exploratory Data Analysis
- Stratified train-test split
- Feature scaling with no data leakage
- Logistic Regression with class weighting
- Random Forest with threshold tuning
- Evaluation using Recall, Precision, ROC-AUC

## Models & Results

### Logistic Regression (threshold = 0.25)
- Accuracy: 92.71%
- Recall (Fraud): 91.84%
- Precision (Fraud): 2.13%
- ROC-AUC: 0.972

### Random Forest (threshold = 0.1) — Final Model
- Accuracy: 99.93%
- Recall (Fraud): 87.76%
- Precision (Fraud): 75.44%
- ROC-AUC: 0.947
- False positives reduced by ~98%

## Tech Stack
- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook
