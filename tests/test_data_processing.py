import pandas as pd
from src.data_processing import add_datetime_features, build_customer_aggregates

def test_add_datetime_features_columns():
    df = pd.DataFrame({"TransactionStartTime": ["2025-01-01 10:15:00"]})
    out = add_datetime_features(df)
    for c in ["tx_hour", "tx_day", "tx_month", "tx_year", "tx_weekday"]:
        assert c in out.columns

def test_build_customer_aggregates_output():
    df = pd.DataFrame({
        "CustomerId": ["C1", "C1", "C2"],
        "TransactionId": ["T1", "T2", "T3"],
        "Amount": [100, 200, 50],
        "Value": [100, 200, 50],
        "TransactionStartTime": ["2025-01-01 10:00:00", "2025-01-02 11:00:00", "2025-01-03 12:00:00"]
    })
    df = add_datetime_features(df)
    out = build_customer_aggregates(df)
    assert "total_amount" in out.columns
    assert out.shape[0] == 2
