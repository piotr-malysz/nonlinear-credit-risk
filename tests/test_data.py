import numpy as np
import pandas as pd

from nlcredit import data, features


def _frame(rows):
    df = pd.DataFrame(rows)
    for col in data.ACCOUNTS:
        if col not in df:
            df[col] = 1.5
    return df


def test_scale_errors_detects_lost_decimal_point():
    df = _frame({"firm": ["a", "a", "b"], "year": [2000, 2001, 2000], "total_assets": [511267.0, 701.854, 6838.0], "revenue": [1024333.0, 874.25, 25088.0]})
    df.loc[df.firm == "b", data.ACCOUNTS] = 25088.0
    errors = data.scale_errors(df)
    col = data.ACCOUNTS.index("total_assets")
    assert errors[0, col]
    assert not errors[1, col]
    assert not errors[2, :].any()


def test_repair_restores_identities():
    clean = {
        "firm": ["a"] * 3,
        "year": [2000, 2001, 2002],
        "failed_firm": [1, 1, 1],
        "current_assets": [50.123, 52.5, 48.751],
        "total_assets": [100.257, 104.5, 99.333],
        "cogs": [60.111, 61.25, 59.875],
        "long_term_debt": [30.0, 30.0, 30.0],
        "depreciation": [5.111, 5.25, 5.333],
        "ebit": [10.222, 11.125, 9.444],
        "inventory": [10.0, 10.0, 10.0],
        "current_liabilities": [20.0, 21.5, 22.5],
        "net_income": [6.25, 6.5, 5.5],
        "retained_earnings": [40.0, 45.5, 49.5],
        "receivables": [12.5, 12.5, 12.5],
        "revenue": [100.0, 101.5, 100.0],
        "market_value": [150.5, 160.5, 140.5],
        "total_liabilities": [60.0, 61.5, 62.5],
    }
    clean["net_sales"] = list(clean["revenue"])
    clean["gross_profit"] = [r - c for r, c in zip(clean["revenue"], clean["cogs"])]
    clean["ebitda"] = [e + d for e, d in zip(clean["ebit"], clean["depreciation"])]
    clean["operating_expenses"] = [r - e for r, e in zip(clean["revenue"], clean["ebitda"])]
    truth = pd.DataFrame(clean)
    raw = truth.copy()
    raw.loc[0, "total_assets"] = 100257.0
    raw.loc[2, "cogs"] = 59875.0
    fixed, summary = data.repair(raw)
    assert np.allclose(fixed[data.ACCOUNTS].to_numpy(), truth[data.ACCOUNTS].to_numpy())
    assert fixed.usable.all()
    assert fixed.default_next_year.tolist() == [0, 0, 1]
    assert summary["after_gross_profit_identity"] == 1.0


def test_lagged_features_require_consecutive_years():
    df = pd.DataFrame({"firm": ["a"] * 4, "year": [2000, 2001, 2003, 2004], "x": [1.0, 2.0, 3.0, 4.0]})
    lag = features._lagged(df, "x", 1)
    assert np.isnan(lag.iloc[0]) and lag.iloc[1] == 1.0 and np.isnan(lag.iloc[2]) and lag.iloc[3] == 3.0
