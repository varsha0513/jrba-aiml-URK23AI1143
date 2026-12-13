import os
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

# ---- my own tests below ----

def test_custom_threshold_boundary():
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_rejects_other_answers():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_rejects_other_answers():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_scaler_fitted_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)
    assert len(X_train) == 30 and len(X_test) == 10
    assert X_train.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)

def test_confusion_counts_order():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)

def test_precision_recall_with_zero_bottom():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)

def test_f1_is_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0

# AI-assisted (Claude), checked by me
def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode").to_dict()
    assert rates == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_writes_files(tmp_path, monkeypatch, capsys):
    data = os.path.abspath("data/customers.csv")
    monkeypatch.chdir(tmp_path)  # write out/ in a temporary folder
    assert prep.main([data]) == 0
    assert "Clean rows: 600" in capsys.readouterr().out
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_features_have_no_leakage_or_location():
    for column in ["final_bill_raised", "customer_id", "area", "area_type"]:
        assert column not in train.FEATURES


def test_group_report():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1],
                                ["B", "A", "A", "B", "B"])
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


def test_tickets_without_text_shows_usage(capsys):
    assert tickets.main([]) == 1
    assert "Usage" in capsys.readouterr().err


def test_unsure_ticket_goes_to_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    assert tickets.predict_ticket(model, "hello") == ("needs_human", 0.36)