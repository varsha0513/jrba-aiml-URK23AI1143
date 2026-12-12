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

    return df


if __name__ == "__main__":
    df = clean_customers(load_raw("data/customers.csv"))
    print(len(df))
    print(df["plan"].unique())
    print(df["area_type"].unique())
    print(df["monthly_fee"].dtype)
    print(df["monthly_fee"].unique())