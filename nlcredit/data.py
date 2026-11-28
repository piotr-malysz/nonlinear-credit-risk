from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_COMMIT = "8bcd8db3b432b1fa6d65e26753b5c9fc6567438d"
SOURCE_URL = f"https://raw.githubusercontent.com/sowide/bankruptcy_dataset/{SOURCE_COMMIT}/american_bankruptcy_dataset.csv"
SOURCE_SHA256 = "d64ed85ae786d75113455ae238feb24015d19716c10ec1de3a90a52eddc7b04a"
DEFAULT_PATH = Path("data") / "american_bankruptcy_dataset.csv"

COLUMNS = {
    "X1": "current_assets",
    "X2": "total_assets",
    "X3": "cogs",
    "X4": "long_term_debt",
    "X5": "depreciation",
    "X6": "ebit",
    "X7": "ebitda",
    "X8": "gross_profit",
    "X9": "inventory",
    "X10": "current_liabilities",
    "X11": "net_income",
    "X12": "retained_earnings",
    "X13": "receivables",
    "X14": "revenue",
    "X15": "market_value",
    "X16": "total_liabilities",
    "X17": "net_sales",
    "X18": "operating_expenses",
}
ACCOUNTS = list(COLUMNS.values())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: Path = DEFAULT_PATH, url: str = SOURCE_URL, expected_sha256: str = SOURCE_SHA256) -> Path:
    path = Path(path)
    if path.exists() and sha256(path) == expected_sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as fh:
        shutil.copyfileobj(response, fh)
    actual = sha256(tmp)
    if expected_sha256 and actual != expected_sha256:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}")
    tmp.replace(path)
    return path


def load_raw(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw = raw.rename(columns={"company_name": "firm", "fyear": "year", **COLUMNS})
    raw["year"] = raw["year"].astype(int)
    raw["failed_firm"] = (raw.pop("status_label") == "failed").astype(int)
    raw["division"] = raw.pop("Division").astype(str)
    raw["major_group"] = raw.pop("MajorGroup").astype(int)
    return raw.sort_values(["firm", "year"]).reset_index(drop=True)


def scale_errors(df: pd.DataFrame) -> np.ndarray:
    values = df[ACCOUNTS].to_numpy(float)
    whole = np.isclose(values, np.round(values), rtol=0.0, atol=1e-9)
    has_fraction = pd.Series((~whole).any(axis=1)).groupby(df["firm"].to_numpy()).transform("any").to_numpy()
    last_digit = np.abs(np.round(values)).astype(np.int64) % 10
    return whole & (last_digit != 0) & has_fraction[:, None]


def identity_checks(df: pd.DataFrame, tol: float = 2e-3) -> pd.DataFrame:
    def close(a, b):
        return np.isclose(a, b, rtol=tol, atol=tol)

    return pd.DataFrame(
        {
            "revenue_equals_net_sales": close(df.revenue, df.net_sales),
            "gross_profit_identity": close(df.gross_profit, df.revenue - df.cogs),
            "ebitda_identity": close(df.ebitda, df.ebit + df.depreciation),
            "operating_expense_identity": close(df.operating_expenses, df.revenue - df.ebitda),
            "current_assets_below_total": df.current_assets <= df.total_assets * (1 + tol),
            "current_liabilities_below_total": df.current_liabilities <= df.total_liabilities * (1 + tol),
        }
    )


def repair(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    errors = scale_errors(df)
    values = df[ACCOUNTS].to_numpy(float)
    df[ACCOUNTS] = np.where(errors, values / 1000.0, values)
    before = identity_checks(raw).mean()
    checks = identity_checks(df)
    after = checks.mean()
    consistent = checks[["gross_profit_identity", "ebitda_identity", "current_assets_below_total", "current_liabilities_below_total"]].all(axis=1)
    df["usable"] = consistent & (df.total_assets > 0) & (df.total_liabilities >= 0) & (df.market_value > 0)
    last = df.groupby("firm").year.transform("max") == df.year
    df["default_next_year"] = (last & (df.failed_firm == 1)).astype(int)
    summary = {
        "rows": len(df),
        "firms": int(df.firm.nunique()),
        "failed_firms": int(df.loc[df.failed_firm == 1, "firm"].nunique()),
        "cells_rescaled": float(errors.mean()),
        "rows_flagged_inconsistent": int((~df.usable).sum()),
        "defaults_on_flagged_rows": int((df.default_next_year.astype(bool) & ~df.usable).sum()),
        **{f"before_{k}": float(v) for k, v in before.items()},
        **{f"after_{k}": float(v) for k, v in after.items()},
    }
    return df, summary


def load(path: Path = DEFAULT_PATH) -> tuple[pd.DataFrame, dict]:
    return repair(load_raw(download(path)))
