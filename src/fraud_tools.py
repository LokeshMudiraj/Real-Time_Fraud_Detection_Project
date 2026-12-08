
from pathlib import Path

import pandas as pd
from langchain.tools import tool


# Locate the project dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_mobile_payments.csv"


def load_fraud_data():
    """Load the project's transaction dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError("Fraud dataset not found.")

    return pd.read_csv(DATA_PATH)


@tool
def get_fraud_summary() -> str:
    """Get total transactions, fraud transactions and overall fraud rate."""

    df = load_fraud_data()

    total = len(df)
    fraud = int(df["is_fraud"].sum())
    fraud_rate = (fraud / total * 100) if total else 0

    return (
        f"Dataset: Synthetic mobile payment transactions\n"
        f"Total transactions: {total}\n"
        f"Fraud transactions: {fraud}\n"
        f"Legitimate transactions: {total - fraud}\n"
        f"Fraud rate: {fraud_rate:.2f}%"
    )


@tool
def get_fraud_by_location() -> str:
    """Find locations with the highest fraudulent transaction counts."""

    df = load_fraud_data()

    result = (
        df.groupby("location")["is_fraud"]
        .agg(total_transactions="count", fraud_count="sum")
    )

    result["fraud_rate"] = (
        result["fraud_count"] / result["total_transactions"] * 100
    )

    result = result.sort_values("fraud_count", ascending=False)

    return (
        "Fraud statistics by location:\n"
        + result.round(2).to_string()
    )


@tool
def get_fraud_by_transaction_type() -> str:
    """Analyze fraud counts and fraud rates by transaction type."""

    df = load_fraud_data()

    result = (
        df.groupby("transaction_type")["is_fraud"]
        .agg(total_transactions="count", fraud_count="sum")
    )

    result["fraud_rate"] = (
        result["fraud_count"] / result["total_transactions"] * 100
    )

    result = result.sort_values("fraud_count", ascending=False)

    return (
        "Fraud statistics by transaction type:\n"
        + result.round(2).to_string()
    )


@tool
def get_fraud_by_device() -> str:
    """Analyze fraud counts and fraud rates by device type."""

    df = load_fraud_data()

    result = (
        df.groupby("device_type")["is_fraud"]
        .agg(total_transactions="count", fraud_count="sum")
    )

    result["fraud_rate"] = (
        result["fraud_count"] / result["total_transactions"] * 100
    )

    result = result.sort_values("fraud_count", ascending=False)

    return (
        "Fraud statistics by device:\n"
        + result.round(2).to_string()
    )


# Tools available to the LangChain assistant
FRAUD_TOOLS = [
    get_fraud_summary,
    get_fraud_by_location,
    get_fraud_by_transaction_type,
    get_fraud_by_device,
]
