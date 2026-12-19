# PhishLens: Intelligent Phishing and Social Engineering Detection Using Explainable Machine Learning

Machine Learning Lab (AIL-301) project, BS (CS)-6A, Fall 2026
Bahria University, Karachi Campus

PhishLens classifies an email as **safe** or **phishing** from its text, gives a **risk score**, and explains the decision by highlighting the words and phrases that drove it (Logistic Regression weights, SHAP and LIME).

## Team

| Name | Role |
|---|---|
| Sakina Aftab (Group Leader) | Data cleaning, EDA, TF-IDF features |
| Rameen Zahid | Model training, tuning and evaluation |
| M Ibad Ur Rehman Khan | SHAP/LIME explainability and Streamlit dashboard |


## Acknowledgement

This project builds on the open-source repository
[Intelligent-Phishing-Detection-System-using-Machine-Learning-Techniques](https://github.com/Satyam62karn/Intelligent-Phishing-Detection-System-using-Machine-Learning-Techniques)
by Satyam62karn. We rewrote the training pipeline and dashboard to add duplicate removal, cross-validation, Naive Bayes, SHAP, LIME and a multi-page Streamlit app.

## What we improved

- Removed empty, conflicting and duplicate emails **before** splitting, so scores are not inflated by leakage.
- Used all the data with class weights instead of undersampling.
- Stratified 80/20 split with 5-fold stratified cross-validation and GridSearchCV (weighted F1).
- Compared four models: Naive Bayes, Logistic Regression, Linear SVM and Random Forest, plus a majority-class baseline.
- Chose the final model by cross-validation score, not by test score.
- Added SHAP, LIME, top words per class and a multi-page Streamlit dashboard.

## Results (held-out test set, 3,419 emails)

| Model | Weighted F1 | Phishing precision | Phishing recall | ROC-AUC |
|---|---|---|---|---|
| Majority baseline | 0.4794 | 0.0000 | 0.0000 | 0.5000 |
| Naive Bayes | 0.9774 | 0.9863 | 0.9533 | 0.9984 |
| Logistic Regression | 0.9865 | 0.9814 | 0.9829 | 0.9984 |
| **Linear SVM (selected)** | 0.9868 | 0.9814 | 0.9837 | 0.9983 |
| Random Forest | 0.9813 | 0.9729 | 0.9774 | 0.9967 |

The saved final model (Linear SVM with probability calibration) scores a weighted F1 of **0.9865**, which meets the project target of at least 0.95.
Dataset after cleaning: 17,091 unique emails (10,663 safe, 6,428 phishing).

## Project structure

```
app.py                  Streamlit dashboard (5 pages)
train_pipeline.py       Cleaning, training, evaluation, SHAP, LIME
text_utils.py           Shared text cleaning and cue-word lists
Phishing_Email.csv      Dataset (Kaggle)
.streamlit/config.toml  Theme and server settings
results/                Created by train_pipeline.py
  models/               phishing_model.joblib, model_info.json
  figures/              Confusion matrices, ROC curves, SHAP, EDA
  metrics_table.csv     Model comparison
  lime_*.html           LIME explanations
```

## Setup

Requires Python 3.12 (recommended) or newer.

```bash
python -m pip install -r requirements.txt
python -m pip install plotly lime nltk joblib
```

## Usage

Train and evaluate (about 10-30 minutes on a laptop CPU):

```bash
python train_pipeline.py --data Phishing_Email.csv
```

Use `--quick` for a fast test run (3-fold CV, fewer trees).

Run the dashboard:

```bash
python -m streamlit run app.py
```

Pages: Home, Analyze email, Model performance, Explainability, Data and method.

## Dataset

[Phishing Emails dataset on Kaggle](https://www.kaggle.com/datasets/subhajournal/phishingemails) (about 18,650 labelled emails, columns `Email Text` and `Email Type`). Used for academic purposes under Kaggle's terms.

## Limitations

- **Dataset style:** many strong "safe" words come from the dataset's sources (for example company and academic terms), so the model partly learns where an email came from. Modern phishing may score lower than it deserves.
- Text only: links, attachments, headers and sender reputation are not analysed.
- English only, one dataset, and tested on held-out data from the same dataset.
- Legitimate emails written in an unusual style may be flagged more often.

## Ethics and responsible use

Pasted emails are processed for the current prediction only and are not stored. The output is decision support (a risk indicator with an explanation), not a final verdict. The system is meant for education and defence and is not a complete security solution.