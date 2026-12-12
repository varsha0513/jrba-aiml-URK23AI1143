# AI-assisted (Claude), checked by me
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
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


def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({"actual": list(y_true), "pred": list(y_pred),
                         "group": list(groups)})
    rows = {}
    for name, part in data.groupby("group"):  # sorted A-Z
        churners = part[part["actual"] == 1]
        recall = churners["pred"].mean() if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["actual"].mean() * 100), 1),
            "predicted_churn_pct": round(float(part["pred"].mean() * 100), 1),
            "recall": round(float(recall), 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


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
    results, pipes = {}, {}
    for name, model in models.items():
        pipes[name] = build_pipeline(model).fit(X_train, y_train)
        results[name] = evaluate(pipes[name], X_test, y_test)
        print(name, results[name])
        (tn, fp), (fn, tp) = results[name]["confusion"]
        # assumes every churner we call stays
        print(f"  estimated cost: Rs {fn * 8388 + (fp + tp) * 50:,}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_pipeline(models["logistic_balanced"]),
                             X_train, y_train, cv=cv, scoring="f1")
    print(f"CV F1 logistic_balanced: {scores.mean():.3f} ± {scores.std():.3f}")

    # leakage experiment: add final_bill_raised on purpose
    Xl_train, Xl_test, yl_train, yl_test = split_data(
        df, FEATURES + ["final_bill_raised"])
    leak = build_pipeline(LogisticRegression(max_iter=1000),
                          categorical=CATEGORICAL + ["final_bill_raised"])
    leak.fit(Xl_train, yl_train)
    results["leakage"] = evaluate(leak, Xl_test, yl_test)
    print("leakage", results["leakage"])

    pred = pipes["logistic_balanced"].predict(X_test)
    print(group_report(y_test, pred, df.loc[X_test.index, "area_type"]))

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())