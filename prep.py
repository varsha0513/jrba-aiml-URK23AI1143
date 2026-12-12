# AI-assisted (Claude), checked by me
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    df = raw.copy()  # work on a copy, so the input does not change

    # R1: remove spaces around every value
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()


        # R3: monthly_fee as a whole number
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "")
        .str.replace(",", "")
        .str.strip()
        .astype(int)
    )

        # R4: churned to 1 / 0, drop unknown answers
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: drop repeated customer ids, keep the first
    df = df.drop_duplicates(subset="customer_id", keep="first")


        # R6: tenure must be a whole number, at least 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[(tenure >= 1) & (tenure % 1 == 0)].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: speed as a number, missing values stay NaN
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: counts as whole numbers, index 0, 1, 2, ...
    for col in ["outages_last_3m", "support_calls_last_3m",
                "late_payments_last_6m"]:
        df[col] = df[col].astype(int)
    df = df.reset_index(drop=True)

    return df


# AI-assisted (Claude), checked by me
def churn_rate_by(df, column):
    # average of 1s and 0s = share who left
    return (df.groupby(column)["churned"].mean() * 100).round(1)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    df = clean_customers(raw)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(df)}")
    print(f"Churn rate: {df['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {df['avg_speed_mbps'].isna().sum()}")

    os.makedirs("out", exist_ok=True)
    df.to_csv("out/customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        churn_rate_by(df, col).plot(kind="bar", ax=ax)
        ax.set_title(f"Churn % by {col}")
        ax.set_ylabel("Churn %")
    fig.tight_layout()
    fig.savefig("out/eda.png")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())