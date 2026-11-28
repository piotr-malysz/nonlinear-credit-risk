from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

TARGET = "default_next_year"
LINEAR = "market_leverage + cash_flow_coverage + roa + working_capital + log_size + market_to_book"
SPLINES = "cr(market_leverage, df=4) + cr(cash_flow_coverage, df=4) + cr(roa, df=4) + cr(working_capital, df=4) + log_size + market_to_book"
EROSION = "coverage_change_3y + loss_years_3y + equity_drawdown_3y"
MATURITY = "short_term_share + quick_gap + short_term_share:market_leverage"

SPECS = {
    "ratio_scorecard": "debt_to_ebitda + current_ratio",
    "linear": LINEAR,
    "nonlinear": SPLINES,
    "nonlinear_erosion": f"{SPLINES} + {EROSION}",
    "nonlinear_erosion_maturity": f"{SPLINES} + {EROSION} + {MATURITY}",
    "nonlinear_erosion_maturity_zombie": f"{SPLINES} + {EROSION} + {MATURITY} + zombie",
}
BOOSTING_FEATURES = [
    "market_leverage",
    "cash_flow_coverage",
    "roa",
    "working_capital",
    "log_size",
    "market_to_book",
    "coverage_change_3y",
    "loss_years_3y",
    "equity_drawdown_3y",
    "short_term_share",
    "quick_gap",
]


@dataclass
class Fitted:
    name: str
    result: object
    nobs: int

    @property
    def loglik(self) -> float:
        return float(self.result.llf)

    @property
    def k(self) -> int:
        return int(self.result.df_model + 1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.result.predict(df), float)


def fit(df: pd.DataFrame, formula: str, name: str = "", cluster: bool = True) -> Fitted:
    model = smf.glm(f"{TARGET} ~ {formula}", data=df, family=sm.families.Binomial())
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if cluster:
            groups = pd.factorize(df["firm"])[0]
            result = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        else:
            result = model.fit()
        result.llf
    return Fitted(name, result, len(df))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    return {
        "log_loss": log_loss(y, p),
        "brier": float(np.mean((y - p) ** 2)),
        "auc": float(roc_auc_score(y, p)),
        "top_decile_capture": float(y[top].sum() / max(y.sum(), 1)),
        "mean_pd": float(p.mean()),
        "default_rate": float(y.mean()),
    }


def split(df: pd.DataFrame, last_train_year: int = 2011) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df.year <= last_train_year].reset_index(drop=True), df[df.year > last_train_year].reset_index(drop=True)


def boosting(train: pd.DataFrame, seed: int = 0) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=seed)
    return clf.fit(train[BOOSTING_FEATURES].to_numpy(), train[TARGET].to_numpy())


def compare(df: pd.DataFrame, last_train_year: int = 2011) -> pd.DataFrame:
    train, test = split(df, last_train_year)
    y = test[TARGET].to_numpy(float)
    rows = []
    full = {}
    for name, formula in SPECS.items():
        f_train = fit(train, formula, name, cluster=False)
        f_full = fit(df, formula, name, cluster=False)
        full[name] = f_full
        rows.append({"model": name, "parameters": f_full.k, "loglik_full_sample": f_full.loglik, "aic_full_sample": f_full.result.aic, **scores(y, f_train.predict(test))})
    clf = boosting(train)
    rows.append({"model": "gradient_boosting", "parameters": np.nan, "loglik_full_sample": np.nan, "aic_full_sample": np.nan, **scores(y, clf.predict_proba(test[BOOSTING_FEATURES].to_numpy())[:, 1])})
    table = pd.DataFrame(rows)
    nested = [("linear", "nonlinear"), ("nonlinear", "nonlinear_erosion"), ("nonlinear_erosion", "nonlinear_erosion_maturity"), ("nonlinear_erosion_maturity", "nonlinear_erosion_maturity_zombie")]
    table["lr_vs_previous"] = np.nan
    table["p_lr_vs_previous"] = np.nan
    for small, big in nested:
        lr = 2.0 * (full[big].loglik - full[small].loglik)
        dof = full[big].k - full[small].k
        table.loc[table.model == big, "lr_vs_previous"] = lr
        table.loc[table.model == big, "p_lr_vs_previous"] = stats.chi2.sf(lr, dof)
    return table


def hinge_profile(df: pd.DataFrame, variable: str, grid: np.ndarray, side: str = "above") -> pd.DataFrame:
    rows = []
    for tau in grid:
        col = f"hinge_{variable}"
        tmp = df.assign(**{col: np.maximum(df[variable] - tau, 0.0) if side == "above" else np.maximum(tau - df[variable], 0.0)})
        f = fit(tmp, f"{LINEAR} + {col}", cluster=False)
        rows.append({"tau": float(tau), "loglik": f.loglik, "slope_linear": float(f.result.params[variable]), "slope_extra": float(f.result.params[col])})
    return pd.DataFrame(rows)


def hinge_bootstrap(df: pd.DataFrame, variable: str, grid: np.ndarray, side: str, reps: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    firms = df["firm"].unique()
    by_firm = {f: idx for f, idx in df.groupby("firm").indices.items()}
    out = np.empty(reps)
    for b in range(reps):
        draw = rng.choice(firms, size=len(firms), replace=True)
        idx = np.concatenate([by_firm[f] for f in draw])
        sample = df.iloc[idx].reset_index(drop=True)
        sample["firm"] = np.repeat(np.arange(len(draw)), [len(by_firm[f]) for f in draw])
        prof = hinge_profile(sample, variable, grid, side)
        out[b] = prof.loc[prof.loglik.idxmax(), "tau"]
    return out


def threshold_table(df: pd.DataFrame, reps: int = 100, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = fit(df, LINEAR, cluster=False).loglik
    rows, profiles = [], []
    for variable, side in (("market_leverage", "above"), ("cash_flow_coverage", "below")):
        grid = np.quantile(df[variable], np.linspace(0.05, 0.95, 19))
        prof = hinge_profile(df, variable, grid, side)
        best = prof.loc[prof.loglik.idxmax()]
        boot = hinge_bootstrap(df, variable, grid, side, reps)
        rows.append(
            {
                "variable": variable,
                "side": side,
                "threshold": best.tau,
                "threshold_lo": float(np.quantile(boot, 0.05)),
                "threshold_hi": float(np.quantile(boot, 0.95)),
                "slope_before": float(best.slope_linear),
                "slope_after": float(best.slope_linear + (best.slope_extra if side == "above" else -best.slope_extra)),
                "sup_lr": float(2.0 * (best.loglik - base)),
                "share_of_firm_years_beyond": float(np.mean(df[variable] > best.tau) if side == "above" else np.mean(df[variable] < best.tau)),
            }
        )
        profiles.append(prof.assign(variable=variable))
        log(f"threshold {variable}: {best.tau:.3f} [{rows[-1]['threshold_lo']:.3f}, {rows[-1]['threshold_hi']:.3f}]")
    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True)


def partial_dependence(df: pd.DataFrame, variable: str, specs=("linear", "nonlinear"), points: int = 60) -> pd.DataFrame:
    grid = np.linspace(*np.quantile(df[variable], [0.02, 0.98]), points)
    base = df.median(numeric_only=True).to_frame().T
    frame = pd.concat([base] * points, ignore_index=True)
    frame[variable] = grid
    frame["firm"] = "x"
    out = pd.DataFrame({"value": grid})
    for name in specs:
        out[name] = fit(df, SPECS[name], cluster=False).predict(frame)
    inside = df[df[variable].between(*np.quantile(df[variable], [0.02, 0.98]))]
    bins = pd.qcut(inside[variable], 20, duplicates="drop")
    emp = inside.groupby(bins, observed=True).agg(value=(variable, "mean"), rate=(TARGET, "mean"), n=(TARGET, "size")).reset_index(drop=True)
    return out, emp


def effects(df: pd.DataFrame) -> pd.DataFrame:
    f = fit(df, SPECS["nonlinear_erosion_maturity_zombie"])
    res = f.result
    rows = []
    for term in ["coverage_change_3y", "loss_years_3y", "equity_drawdown_3y", "short_term_share", "quick_gap", "short_term_share:market_leverage", "zombie"]:
        rows.append({"term": term, "coef": float(res.params[term]), "se_firm_cluster": float(res.bse[term]), "z": float(res.tvalues[term]), "p": float(res.pvalues[term]), "odds_ratio": float(np.exp(res.params[term]))})
    raw = df.groupby("zombie")[TARGET].mean()
    rows.append({"term": "default_rate_zombie", "coef": float(raw.get(1.0, np.nan))})
    rows.append({"term": "default_rate_non_zombie", "coef": float(raw.get(0.0, np.nan))})
    return pd.DataFrame(rows)
