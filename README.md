# Fraud and Suspicious Transaction Detection

DS-505 Data Mining semester project, MNS University of Agriculture, Multan.
Scenario 7: Utility Bill Payment Portal. Level 2: Option A (Streamlit dashboard).

**Student:** Sami Ullah (2024-UAM-4625) | **Submitted to:** Ma'am Laraib Noor

## What it does
Scores a utility bill payment with a Random Forest model and six business rules, then returns **Approve**, **Review** or **Block** with a reason.

## Folders
- `src/` - generator, pipeline, predict.py
- `notebooks/` - full analysis notebook
- `tests/` - pytest unit tests
- `data/` - small data sample and result tables
- `app.py` - dashboard
- `model.pkl` - saved model
- `report/` - project report (PDF)

## Setup (Python 3.12)
    python -m pip install -r requirements.txt

## Run
    python -m streamlit run app.py
    python src/predict.py data/sample_transactions.csv data/predictions.csv
    python -m pytest tests -v
    python src/generator.py

`src/generator.py` recreates the full 24,000-row dataset (seed 42).

## Notebook
Open in Google Colab, choose Runtime > Restart and run all, and upload `creditcard.csv` when asked.

## Benchmark data
ULB Machine Learning Group, Credit Card Fraud Detection (Database Contents License v1.0):
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud . The file is not stored in this repository.

## Repository
- Link: ADD_LINK
- Final commit hash: ADD_HASH
