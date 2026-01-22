# Setup
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from scipy.stats import pearsonr, spearmanr
from statsmodels.tsa.stattools import grangercausalitytests

LABELS = ["negative","neutral","positive"]

#Load data

news = pd.read_csv("news_sample.csv")
inv  = pd.read_csv("sample/investments_sample.csv" )

news["date"] = pd.to_datetime(news["date"])
inv["date"]  = pd.to_datetime(inv["date"])

news.head()

# EDA
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=2)
X = tfidf.fit_transform(news["text"].astype(str))
y = news["label"].astype(str).str.lower()

X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, news, test_size=0.2, random_state=42, stratify=y
)

X_train.shape, X_test.shape

# Train & Compare Models (NB, SVM, RF, GB)
models = {
    "NaiveBayes": MultinomialNB(),
    "SVM": CalibratedClassifierCV(LinearSVC(), cv=3),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

rows = []
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
    acc = rep["accuracy"]
    f1w = rep["weighted avg"]["f1-score"]
    auc = None
    if hasattr(m, "predict_proba"):
        proba = m.predict_proba(X_test)
        y_bin = label_binarize(y_test, classes=LABELS)
        auc = roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
    rows.append({"model": name, "accuracy": acc, "f1_weighted": f1w, "auc_macro_ovr": auc})

results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
results

# Confusion Matrix
best_name = results.iloc[0]["model"]
best_model = models[best_name]
pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, pred, labels=LABELS)
pd.DataFrame(cm, index=[f"true_{c}" for c in LABELS], columns=[f"pred_{c}" for c in LABELS])

# Daily Sentiment Index and Correlation with Returns
if not hasattr(best_model, "predict_proba"):
    raise RuntimeError("Choose a model with predict_proba (e.g., calibrated SVM, NB, RF, GB).")

proba = best_model.predict_proba(X_test)
proba_neg = proba[:, LABELS.index("negative")]
proba_pos = proba[:, LABELS.index("positive")]

tmp = df_test[["date"]].copy()
tmp["sent_index"] = proba_pos - proba_neg

daily = tmp.groupby(tmp["date"].dt.date)["sent_index"].mean().reset_index()
daily["date"] = pd.to_datetime(daily["date"])
daily.head()

inv_sorted = inv.sort_values("date").copy()
inv_sorted["return_1d"] = inv_sorted["close"].pct_change()

merged = pd.merge(daily, inv_sorted, on="date", how="inner").dropna(subset=["sent_index","return_1d"]).sort_values("date")
merged.head()
def corr_stats(x, y):
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    return {
        "n": int(len(x)),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_r": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }

corr_lag0 = corr_stats(merged["sent_index"], merged["return_1d"])
corr_lag1 = corr_stats(merged["sent_index"].shift(1).dropna(), merged["return_1d"].iloc[1:])

corr_lag0, corr_lag1

# Test
data = merged[["return_1d","sent_index"]].dropna()
if len(data) >= 10:
    res = grangercausalitytests(data, maxlag=3, verbose=False)
    {lag: res[lag][0]["ssr_ftest"][1] for lag in res.keys()}
else:
    "Not enough rows for Granger test; use a larger dataset." 