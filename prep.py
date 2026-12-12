# AI-assisted (Claude), checked by me
import sys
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


if __name__ == "__main__":
    df = clean_customers(load_raw("data/customers.csv"))
    print(len(df))
    print(df["avg_speed_mbps"].isna().sum())
    print(df["churned"].sum())