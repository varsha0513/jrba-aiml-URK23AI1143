# AI-assisted (Claude), checked by me
import sys

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m",
           "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    number_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # fill missing values
        ("scale", StandardScaler()),                   # same scale for all
    ])
    columns = ColumnTransformer([
        ("num", number_steps, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", columns), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def main():
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(len(X_train), len(X_test))

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000,
                                                class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        print(name, evaluate(pipe, X_test, y_test))

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balanced = build_pipeline(models["logistic_balanced"])
    scores = cross_val_score(balanced, X_train, y_train, cv=cv, scoring="f1")
    print(f"CV F1 logistic_balanced: {scores.mean():.3f} ± {scores.std():.3f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())