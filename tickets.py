# AI-assisted (Claude), checked by me
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)  # keep letters, digits, spaces
    return re.sub(r" +", " ", text).strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    words = model.named_steps["tfidf"].get_feature_names_out()
    nb = model.named_steps["nb"]
    row = list(nb.classes_).index(category)
    # highest score first, ties A-Z
    ranked = sorted(zip(-nb.feature_log_prob_[row], words))
    return [str(word) for _, word in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    category = str(model.classes_[best])
    if probs[best] < min_confidence:
        category = "needs_human"
    return category, round(float(probs[best]), 2)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv or not argv[0].strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, p = predict_ticket(model, argv[0])
    if category == "needs_human":
        print(f"needs_human ({p:.2f}) - send to a support agent")
    else:
        print(f"{category} ({p:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())