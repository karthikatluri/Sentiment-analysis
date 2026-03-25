"""
train_and_save.py
─────────────────
Run this script once on your local machine (or Colab) to train the
XGBoost pipeline and save it as best_pipeline.pkl.

Usage:
    python train_and_save.py --data "dataset -P582.xlsx"
"""

import argparse
import re
import nltk
import joblib
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

# ── NLTK ──────────────────────────────────────────────────────────────────────
for resource, pkg in [
    ("corpora/stopwords",       "stopwords"),
    ("corpora/wordnet",         "wordnet"),
    ("sentiment/vader_lexicon", "vader_lexicon"),
]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(pkg)

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    text  = str(text).lower()
    text  = re.sub(r"[^a-zA-Z\s]", "", text)
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

def main(data_path: str, output_path: str = "best_pipeline.pkl", n_iter: int = 10):
    print(f"Loading data from: {data_path}")
    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)
    df.columns = df.columns.str.lower().str.strip()

    print("Cleaning text…")
    df["Clean_Text"] = df["body"].astype(str).apply(clean_text)

    print("Running VADER labelling…")
    analyzer = SentimentIntensityAnalyzer()
    df["vader_score"] = df["Clean_Text"].apply(
        lambda x: analyzer.polarity_scores(x)["compound"]
    )
    df["vader_sentiment"] = df["vader_score"].apply(
        lambda x: "positive" if x > 0 else ("negative" if x < 0 else "neutral")
    )

    le = LabelEncoder()
    df["sentiment"] = le.fit_transform(df["vader_sentiment"])
    print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

    x = df["Clean_Text"]
    y = df["sentiment"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    print(f"Train: {len(x_train)} | Test: {len(x_test)}")

    pipeline = Pipeline([
        ("tfidf",          TfidfVectorizer(max_features=1000)),
        ("xgb_classifier", XGBClassifier(random_state=42, eval_metric="mlogloss")),
    ])

    param_distributions = {
        "xgb_classifier__n_estimators":    randint(50, 500),
        "xgb_classifier__learning_rate":   uniform(0.01, 0.3),
        "xgb_classifier__max_depth":       randint(3, 10),
        "xgb_classifier__subsample":       uniform(0.6, 0.4),
        "xgb_classifier__colsample_bytree": uniform(0.6, 0.4),
        "xgb_classifier__gamma":           uniform(0, 0.5),
        "xgb_classifier__min_child_weight": randint(1, 10),
    }

    print(f"Running RandomizedSearchCV (n_iter={n_iter}, cv=3)…")
    rs = RandomizedSearchCV(
        estimator          = pipeline,
        param_distributions= param_distributions,
        n_iter             = n_iter,
        cv                 = 3,
        scoring            = "accuracy",
        verbose            = 1,
        random_state       = 42,
        n_jobs             = -1,
    )
    rs.fit(x_train, y_train)

    best = rs.best_estimator_
    print("Best params:", rs.best_params_)

    y_pred = best.predict(x_test)
    print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    joblib.dump(best, output_path)
    print(f"\nPipeline saved → {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="dataset -P582.xlsx", help="Path to dataset")
    parser.add_argument("--output", default="best_pipeline.pkl",  help="Output .pkl path")
    parser.add_argument("--n_iter", type=int, default=10,          help="RandomizedSearch iterations")
    args = parser.parse_args()
    main(args.data, args.output, args.n_iter)
