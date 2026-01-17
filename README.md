# Diabetes Risk Prediction - End-to-End ML Project (XGBoost + Streamlit)

## Overview
An end-to-end machine learning project that predicts diabetes risk using clinical features.
Includes preprocessing, model training (XGBoost), evaluation (ROC-AUC, CV), and a Streamlit web app.

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn
- XGBoost
- Streamlit

## ML Highlights
- Cleaned medically invalid zeros; treated as missing; imputed with median
- Trained XGBoost classifier
- Evaluated with ROC-AUC and Stratified 5-Fold CV

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

## Data Setup
This project expects a CSV at `data/diabetes.csv`. The dataset is not committed to Git.

1) Download or copy your dataset to `data/diabetes.csv`
2) Train the model:
```bash
python src/train.py
```
3) Launch the app:
```bash
streamlit run app.py
```
