from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL = ["market_leverage", "cash_flow_coverage", "roa", "working_capital", "log_size", "market_to_book"]
EROSION = ["coverage_change_3y", "loss_years_3y", "equity_drawdown_3y"]
MATURITY = ["short_term_share", "quick_gap"]


def _ratio(a, b, lo, hi):
    out = np.where(np.abs(b) > 1e-9, a / np.where(np.abs(b) > 1e-9, b, 1.0), np.nan)
    return np.clip(out, lo, hi)


def _lagged(df: pd.DataFrame, column: str, lag: int) -> pd.Series:
    shifted = df.groupby("firm")[column].shift(lag)
    year = df.groupby("firm")["year"].shift(lag)
    return shifted.where(df["year"] - year == lag)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["firm", "year", "division", "major_group", "default_next_year", "usable"]].copy()
    ta, tl, mv = df.total_assets, df.total_liabilities, df.market_value
    out["book_leverage"] = _ratio(tl, ta, 0.0, 3.0)
    out["market_leverage"] = _ratio(tl, tl + mv, 0.0, 1.0)
    out["cash_flow_coverage"] = _ratio(df.ebitda, tl, -2.0, 2.0)
    out["debt_to_ebitda"] = np.where(df.ebitda > 0, _ratio(df.long_term_debt, df.ebitda, 0.0, 50.0), 50.0)
    out["roa"] = _ratio(df.net_income, ta, -2.0, 1.0)
    out["ebit_to_assets"] = _ratio(df.ebit, ta, -2.0, 1.0)
    out["retained_earnings"] = _ratio(df.retained_earnings, ta, -10.0, 2.0)
    out["working_capital"] = _ratio(df.current_assets - df.current_liabilities, ta, -2.0, 1.0)
    out["current_ratio"] = _ratio(df.current_assets, df.current_liabilities, 0.0, 20.0)
    out["short_term_share"] = _ratio(df.current_liabilities, tl, 0.0, 1.0)
    out["quick_gap"] = _ratio(df.current_liabilities - (df.current_assets - df.inventory), ta, -1.0, 2.0)
    out["log_size"] = np.log(ta.clip(lower=1e-3))
    out["market_to_book"] = np.log(_ratio(mv + tl, ta, 0.05, 50.0))
    out["equity_buffer"] = 1.0 - out["book_leverage"].clip(upper=2.0)
    out["loss"] = (df.ebit < 0).astype(float)
    tmp = out[["firm", "year", "cash_flow_coverage", "equity_buffer", "loss"]].copy()
    cov3 = _lagged(tmp, "cash_flow_coverage", 3)
    out["coverage_change_3y"] = (out["cash_flow_coverage"] - cov3).clip(-2.0, 2.0)
    loss1, loss2 = _lagged(tmp, "loss", 1), _lagged(tmp, "loss", 2)
    out["loss_years_3y"] = out["loss"] + loss1 + loss2
    eq_hist = pd.concat([out["equity_buffer"], _lagged(tmp, "equity_buffer", 1), _lagged(tmp, "equity_buffer", 2), _lagged(tmp, "equity_buffer", 3)], axis=1)
    out["equity_drawdown_3y"] = (eq_hist.max(axis=1, skipna=False) - out["equity_buffer"]).clip(0.0, 2.0)
    q_median = out.groupby("year")["market_to_book"].transform("median")
    out["zombie"] = ((out["loss_years_3y"] == 3) & (out["market_to_book"] < q_median)).astype(float).where(out["loss_years_3y"].notna())
    return out


def sample(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    keep = features["usable"] & features[columns].notna().all(axis=1) & np.isfinite(features[columns]).all(axis=1)
    return features[keep].reset_index(drop=True)
