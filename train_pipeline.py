"""
train_pipeline.py
Intelligent Phishing and Social Engineering Detection - training pipeline
(matches the project proposal)

Steps
  1. Load + clean data (missing values, HTML, URLs, e-mails, lemmatizing)
  2. Remove empty texts, conflicting labels and DUPLICATES *before* splitting
  3. Light EDA (class balance, length, cue words)
  4. Stratified 80/20 split
  5. Majority-class baseline + Naive Bayes, Logistic Regression, Random Forest,
     Linear SVM; 5-fold stratified CV + GridSearchCV (weighted F1)
  6. Test-set evaluation (precision, recall, F1, ROC-AUC, confusion matrices)
  7. Best model chosen by CROSS-VALIDATION score (test set is never used to pick)
  8. SHAP (global) + LIME (individual) + top-10 words per class
  9. Save model + artifacts for the Streamlit app

Run:
    python train_pipeline.py --data Phishing_Email.csv
    python train_pipeline.py --data Phishing_Email.csv --quick   # fast test run
"""
import argparse
import json
import os
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from text_utils import CUE_LEXICON, categorize_term, clean_text

warnings.filterwarnings("ignore")
SEED = 42
CLASS_NAMES = ["Safe", "Phishing"]


# ----------------------------------------------------------------- helpers
def log(msg):
    print(msg, flush=True)


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"   saved {path}")


def make_pipe(clf, cache_dir):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            ("clf", clf),
        ],
        memory=cache_dir,  # TF-IDF is fitted once per CV fold, then cached
    )


def get_scores(model, X):
    """Probability of 'phishing' (or a decision score if no probabilities)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# --------------------------------------------------------------- 1. data
def load_and_clean(path, out_dir):
    log("\n[1/8] Loading and cleaning data ...")
    df = pd.read_csv(path)
    df = df[[c for c in df.columns if not str(c).lower().startswith("unnamed")]]
    df = df.rename(columns={"Email Text": "raw", "Email Type": "label_text"})
    log(f"   rows loaded: {len(df)}")

    before = len(df)
    df = df.dropna(subset=["raw", "label_text"])
    log(f"   removed {before - len(df)} rows with missing text/label")

    label_map = {"Safe Email": 0, "Phishing Email": 1}
    df = df[df["label_text"].isin(label_map)].copy()
    df["label"] = df["label_text"].map(label_map).astype(int)

    t0 = time.time()
    df["clean"] = df["raw"].astype(str).map(clean_text)
    log(f"   cleaned text in {time.time() - t0:.0f}s")

    # too short after cleaning
    before = len(df)
    df = df[df["clean"].str.split().str.len() >= 3]
    log(f"   removed {before - len(df)} emails with < 3 words after cleaning")

    # same text with different labels -> ambiguous, drop all copies
    nunique = df.groupby("clean")["label"].transform("nunique")
    before = len(df)
    df = df[nunique == 1]
    log(f"   removed {before - len(df)} rows with conflicting labels")

    # duplicates (BEFORE splitting, so no train/test leakage)
    before = len(df)
    df = df.drop_duplicates(subset="clean", keep="first")
    log(f"   removed {before - len(df)} duplicate emails")

    df = df.reset_index(drop=True)
    counts = df["label"].value_counts().sort_index()
    log(f"   final size: {len(df)} | safe={counts.get(0, 0)} phishing={counts.get(1, 0)}")
    df[["raw", "clean", "label"]].to_csv(os.path.join(out_dir, "cleaned_emails.csv"), index=False)
    return df


# ---------------------------------------------------------------- 2. EDA
def run_eda(df, fig_dir):
    log("\n[2/8] Exploratory data analysis ...")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(x=df["label"].map(dict(enumerate(CLASS_NAMES))), ax=ax[0],
                  order=CLASS_NAMES, palette=["#4C9F70", "#D9534F"])
    ax[0].set_title("Class distribution")
    ax[0].set_xlabel("")
    df = df.assign(n_words=df["clean"].str.split().str.len())
    for lab, name in enumerate(CLASS_NAMES):
        ax[1].hist(df.loc[df["label"] == lab, "n_words"].clip(upper=df["n_words"].quantile(0.99)),
                   bins=50, alpha=0.6, label=name)
    ax[1].set_title("Email length (words, clipped at 99th percentile)")
    ax[1].legend()
    savefig(os.path.join(fig_dir, "eda_class_and_length.png"))

    # share of emails containing at least one cue word, per class
    rows = []
    tokens = df["clean"].str.split().map(set)
    for cat, vocab in CUE_LEXICON.items():
        has = tokens.map(lambda s: bool(s & vocab))
        for lab, name in enumerate(CLASS_NAMES):
            rows.append([cat, name, has[df["label"] == lab].mean() * 100])
    cue = pd.DataFrame(rows, columns=["cue", "class", "pct_emails"])
    plt.figure(figsize=(8, 4))
    sns.barplot(data=cue, x="cue", y="pct_emails", hue="class",
                palette=["#4C9F70", "#D9534F"])
    plt.ylabel("% of emails with at least one cue word")
    plt.title("Deceptive-cue words by class")
    savefig(os.path.join(fig_dir, "eda_cue_words.png"))
    log("   length stats (words):\n" + df.groupby("label")["n_words"].describe().round(0).to_string())


# ------------------------------------------------------------ 3. models
def build_models(quick):
    trees = 100 if quick else 200
    return {
        "Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"clf__C": [0.5, 2, 10, 50]},
        ),
        "Linear SVM": (
            LinearSVC(class_weight="balanced", max_iter=5000),
            {"clf__C": [0.1, 0.5, 1, 5]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=trees, class_weight="balanced",
                                   random_state=SEED, n_jobs=1),
            {"clf__max_depth": [None, 60], "clf__min_samples_leaf": [1, 3]},
        ),
    }


def evaluate(name, model, Xtr, ytr, Xte, yte, cv_score):
    pred = model.predict(Xte)
    scores = get_scores(model, Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    row = {
        "Model": name,
        "CV weighted F1": cv_score,
        "Train weighted F1": f1_score(ytr, model.predict(Xtr), average="weighted"),
        "Test accuracy": accuracy_score(yte, pred),
        "Test weighted F1": f1_score(yte, pred, average="weighted"),
        "Phishing precision": p[1],
        "Phishing recall": r[1],
        "Phishing F1": f[1],
        "Safe precision": p[0],
        "Safe recall": r[0],
        "ROC-AUC": roc_auc_score(yte, scores),
        "False positives": int(cm[0, 1]),
        "False negatives": int(cm[1, 0]),
    }
    return row, cm, roc_curve(yte, scores)


# ----------------------------------------------------------- 4. explain
def explain(lr_pipe, final_model, train_df, test_df, out_dir, fig_dir, quick):
    log("\n[7/8] Explainability (top words, SHAP, LIME) ...")
    tfidf, clf = lr_pipe.named_steps["tfidf"], lr_pipe.named_steps["clf"]
    names = np.array(tfidf.get_feature_names_out())

    # ---- top-10 words per class from LR coefficients, linked to deceptive cues
    coef = clf.coef_[0]
    order = np.argsort(coef)
    top_phish, top_safe = order[::-1][:10], order[:10]
    rows = []
    for cls, idx in (("Phishing", top_phish), ("Safe", top_safe)):
        for i in idx:
            rows.append([cls, names[i], round(float(coef[i]), 3), categorize_term(names[i])])
    top_df = pd.DataFrame(rows, columns=["class", "word_or_phrase", "LR_coefficient", "deceptive_cue"])
    top_df.to_csv(os.path.join(out_dir, "top_words_logreg.csv"), index=False)
    log("   top phishing words/phrases (LR coefficients):\n" +
        top_df[top_df["class"] == "Phishing"].to_string(index=False))
    log("   top safe words/phrases:\n" + top_df[top_df["class"] == "Safe"].to_string(index=False))

    plt.figure(figsize=(8, 6))
    sel = np.concatenate([top_safe[::-1], top_phish[::-1]])
    plt.barh(names[sel], coef[sel], color=["#4C9F70"] * 10 + ["#D9534F"] * 10)
    plt.axvline(0, color="k", lw=0.8)
    plt.title("Logistic Regression: top 10 words/phrases per class")
    savefig(os.path.join(fig_dir, "top_words_logreg.png"))

    # term weights for fast highlighting in the Streamlit app
    keep = np.argsort(np.abs(coef))[::-1][:4000]
    joblib.dump({names[i]: float(coef[i]) for i in keep}, os.path.join(out_dir, "term_weights.joblib"))

    # ---- SHAP (global importance) on Logistic Regression
    try:
        import shap

        rng = np.random.RandomState(SEED)
        n_bg, n_ex = (50, 100) if quick else (100, 300)
        bg = tfidf.transform(train_df["clean"].sample(n_bg, random_state=SEED)).toarray()
        ex = tfidf.transform(test_df["clean"].sample(min(n_ex, len(test_df)), random_state=SEED)).toarray()
        sv = shap.LinearExplainer(clf, bg).shap_values(ex)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        mean_abs = np.abs(sv).mean(axis=0)
        top = np.argsort(mean_abs)[::-1][:10]
        shap_df = pd.DataFrame({"word_or_phrase": names[top], "mean_abs_SHAP": mean_abs[top].round(4),
                                "deceptive_cue": [categorize_term(names[i]) for i in top]})
        shap_df.to_csv(os.path.join(out_dir, "top_words_shap.csv"), index=False)
        log("   top-10 words by mean |SHAP|:\n" + shap_df.to_string(index=False))
        shap.summary_plot(sv, ex, feature_names=names, max_display=20, show=False)
        savefig(os.path.join(fig_dir, "shap_summary_logreg.png"))
    except Exception as e:  # keep the pipeline alive if SHAP misbehaves
        log(f"   WARNING: SHAP step skipped ({type(e).__name__}: {e})")

    # ---- LIME (individual predictions) on the FINAL model
    try:
        from lime.lime_text import LimeTextExplainer

        explainer = LimeTextExplainer(class_names=CLASS_NAMES, random_state=SEED)

        def predict_fn(texts):
            return final_model.predict_proba([clean_text(t) for t in texts])

        n_samples = 500 if quick else 1500
        lime_rows = []
        for lab, name in enumerate(CLASS_NAMES):
            picks = test_df[test_df["label"] == lab].sample(3, random_state=SEED)
            for k, (_, r) in enumerate(picks.iterrows()):
                text = str(r["raw"])[:3000]
                exp = explainer.explain_instance(text, predict_fn, num_features=10, num_samples=n_samples)
                exp.save_to_file(os.path.join(out_dir, f"lime_{name.lower()}_{k + 1}.html"))
                for w, wt in exp.as_list():
                    lime_rows.append([name, k + 1, w, round(wt, 4)])
        pd.DataFrame(lime_rows, columns=["true_class", "example", "word", "lime_weight"]).to_csv(
            os.path.join(out_dir, "lime_examples.csv"), index=False)
        log("   LIME explanations saved as HTML files in the results folder")
    except Exception as e:
        log(f"   WARNING: LIME step skipped ({type(e).__name__}: {e})")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Phishing_Email.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="3-fold CV, fewer trees (fast test run)")
    args = ap.parse_args()

    out_dir = args.out
    fig_dir = os.path.join(out_dir, "figures")
    model_dir = os.path.join(out_dir, "models")
    cache_dir = os.path.join(out_dir, "cache")
    for d in (out_dir, fig_dir, model_dir, cache_dir):
        os.makedirs(d, exist_ok=True)

    df = load_and_clean(args.data, out_dir)
    run_eda(df, fig_dir)

    # ---- split
    log("\n[3/8] Stratified 80/20 split ...")
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    Xtr, ytr = train_df["clean"], train_df["label"]
    Xte, yte = test_df["clean"], test_df["label"]
    log(f"   train={len(train_df)} test={len(test_df)}")

    cv_folds = 3 if args.quick else 5
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    # ---- baselines + models
    log(f"\n[4/8] Training ({cv_folds}-fold stratified CV, GridSearchCV, scoring = weighted F1) ...")
    rows, cms, rocs, fitted = [], {}, {}, {}

    dummy = make_pipe(DummyClassifier(strategy="most_frequent"), cache_dir).fit(Xtr, ytr)
    row, cm, roc = evaluate("Majority baseline", dummy, Xtr, ytr, Xte, yte, np.nan)
    rows.append(row); cms["Majority baseline"] = cm; rocs["Majority baseline"] = roc

    for name, (clf, grid) in build_models(args.quick).items():
        t0 = time.time()
        gs = GridSearchCV(make_pipe(clf, cache_dir), grid, cv=skf, scoring="f1_weighted",
                          n_jobs=-1, refit=True)
        gs.fit(Xtr, ytr)
        fitted[name] = gs.best_estimator_
        row, cm, roc = evaluate(name, gs.best_estimator_, Xtr, ytr, Xte, yte, gs.best_score_)
        rows.append(row); cms[name] = cm; rocs[name] = roc
        log(f"   {name:<20} best params={gs.best_params_}  CV F1={gs.best_score_:.4f}  "
            f"test F1={row['Test weighted F1']:.4f}  ({time.time() - t0:.0f}s)")

    # ---- results table
    log("\n[5/8] Results on the held-out test set")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "metrics_table.csv"), index=False)
    show = res.drop(columns=["Safe precision", "Safe recall"]).round(4)
    log(show.to_string(index=False))

    # ---- model selection by CROSS-VALIDATION (not by test score)
    cand = res[res["Model"] != "Majority baseline"].reset_index(drop=True)
    best_name = cand.loc[cand["CV weighted F1"].idxmax(), "Model"]
    log(f"\n   Selected model (best CV weighted F1): {best_name}")
    best_pipe = fitted[best_name]

    # SVM has no probabilities -> calibrate so the risk score is meaningful
    if best_name == "Linear SVM":
        final_model = CalibratedClassifierCV(best_pipe, cv=5, method="sigmoid").fit(Xtr, ytr)
        log("   (Linear SVM wrapped in CalibratedClassifierCV to get probabilities)")
    else:
        final_model = best_pipe

    pred = final_model.predict(Xte)
    final_f1 = f1_score(yte, pred, average="weighted")
    base_f1 = res.loc[res["Model"] == "Majority baseline", "Test weighted F1"].iloc[0]
    nb_f1 = res.loc[res["Model"] == "Naive Bayes", "Test weighted F1"].iloc[0]
    log(f"   Final model test weighted F1 = {final_f1:.4f} | majority baseline = {base_f1:.4f} "
        f"| Naive Bayes baseline = {nb_f1:.4f}")
    log(f"   Beats both baselines: {final_f1 > base_f1 and final_f1 >= nb_f1}")
    log(f"   Objective 3 (weighted F1 >= 0.95): {'MET' if final_f1 >= 0.95 else 'NOT MET'}")
    log("\n" + classification_report(yte, pred, target_names=CLASS_NAMES, digits=4))

    # ---- figures
    log("[6/8] Saving figures ...")
    names = list(cms)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, n in zip(axes.ravel(), names):
        sns.heatmap(cms[n], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_title(n); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    savefig(os.path.join(fig_dir, "confusion_matrices.png"))

    plt.figure(figsize=(7, 6))
    for n, (fpr, tpr, _) in rocs.items():
        auc = res.loc[res["Model"] == n, "ROC-AUC"].iloc[0]
        plt.plot(fpr, tpr, label=f"{n} (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves (test set)"); plt.legend(loc="lower right")
    savefig(os.path.join(fig_dir, "roc_curves.png"))

    res.set_index("Model")[["Test weighted F1", "Phishing precision", "Phishing recall", "ROC-AUC"]] \
        .plot(kind="bar", figsize=(10, 5), ylim=(0.4, 1.02))
    plt.title("Model comparison (test set)"); plt.xticks(rotation=20, ha="right")
    savefig(os.path.join(fig_dir, "model_comparison.png"))

    # ---- explainability
    explain(fitted["Logistic Regression"], final_model, train_df, test_df, out_dir, fig_dir, args.quick)

    # ---- save for the app
    log("\n[8/8] Saving model ...")
    joblib.dump(final_model, os.path.join(model_dir, "phishing_model.joblib"))
    meta = {
        "selected_model": best_name,
        "test_weighted_f1": float(final_f1),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "cv_folds": cv_folds,
        "note": "Input to the model is text cleaned with text_utils.clean_text()",
    }
    with open(os.path.join(model_dir, "model_info.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"   saved {model_dir}/phishing_model.joblib")
    log("\nDone. Everything is in the '" + out_dir + "' folder.")


if __name__ == "__main__":  # required on Windows because GridSearchCV uses multiprocessing
    main()
