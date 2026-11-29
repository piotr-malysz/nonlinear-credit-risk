from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import stateful_transform
from patsy.mgcv_cubic_splines import CR
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


class _CRFullRank(CR):
    """Natural cubic regression spline without its first column.

    The full basis sums to one, so next to the intercept one column is redundant and the design matrix is rank
    deficient. Dropping it spans the same functions (identical fits) with a full-rank design, which keeps the
    clustered covariance and the Wald tests well defined."""

    def transform(self, *args, **kwargs):
        out = super().transform(*args, **kwargs)
        return out.iloc[:, 1:] if isinstance(out, pd.DataFrame) else np.asarray(out)[:, 1:]


ncs = stateful_transform(_CRFullRank)

TARGET = "default_next_year"
LINEAR = "market_leverage + cash_flow_coverage + roa + working_capital + log_size + market_to_book"
SPLINES = "ncs(market_leverage, df=4) + ncs(cash_flow_coverage, df=4) + ncs(roa, df=4) + ncs(working_capital, df=4) + log_size + market_to_book"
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


def compare(df: pd.DataFrame, last_train_year: int = 2011, reps: int = 500) -> pd.DataFrame:
    train, test = split(df, last_train_year)
    y = test[TARGET].to_numpy(float)
    rows = []
    full = {}
    preds = {}
    for name, formula in SPECS.items():
        f_train = fit(train, formula, name, cluster=False)
        f_full = fit(df, formula, name, cluster=False)
        full[name] = f_full
        preds[name] = f_train.predict(test)
        rows.append({"model": name, "parameters": f_full.k, "loglik_full_sample": f_full.loglik, "aic_full_sample": f_full.result.aic, **scores(y, preds[name])})
    clf = boosting(train)
    preds["gradient_boosting"] = clf.predict_proba(test[BOOSTING_FEATURES].to_numpy())[:, 1]
    rows.append({"model": "gradient_boosting", "parameters": np.nan, "loglik_full_sample": np.nan, "aic_full_sample": np.nan, **scores(y, preds["gradient_boosting"])})
    table = pd.DataFrame(rows)
    if reps:
        table = table.merge(_block_bootstrap_scores(test, preds, "linear", reps), on="model", how="left")
    nested = [("linear", "nonlinear"), ("nonlinear", "nonlinear_erosion"), ("nonlinear_erosion", "nonlinear_erosion_maturity"), ("nonlinear_erosion_maturity", "nonlinear_erosion_maturity_zombie")]
    table["lr_vs_previous"] = np.nan
    table["p_lr_vs_previous"] = np.nan
    for small, big in nested:
        lr = 2.0 * (full[big].loglik - full[small].loglik)
        dof = full[big].k - full[small].k
        table.loc[table.model == big, "lr_vs_previous"] = lr
        table.loc[table.model == big, "p_lr_vs_previous"] = stats.chi2.sf(lr, dof)
    wald_tests = nested_tests(df)
    table["wald_firm_cluster_vs_previous"] = np.nan
    table["p_wald_firm_cluster_vs_previous"] = np.nan
    for (_, big), (_, w) in zip(nested, wald_tests.iterrows()):
        table.loc[table.model == big, "wald_firm_cluster_vs_previous"] = w.wald
        table.loc[table.model == big, "p_wald_firm_cluster_vs_previous"] = w.p
    return table


def wald(result, R: np.ndarray) -> tuple[float, int, float]:
    """Wald test of R b = 0 with the covariance of the fit (firm-clustered when the fit is clustered)."""
    b = np.asarray(result.params, float)
    V = np.asarray(result.cov_params(), float)
    r = R @ b
    W = float(r @ np.linalg.pinv(R @ V @ R.T) @ r)
    dof = int(np.linalg.matrix_rank(R))
    return W, dof, float(stats.chi2.sf(W, dof))


def _selector(names: list[str], terms: list[str]) -> np.ndarray:
    rows = [i for i, n in enumerate(names) if n in terms]
    R = np.zeros((len(rows), len(names)))
    R[np.arange(len(rows)), rows] = 1.0
    return R


def _linearity_restrictions(f: Fitted, df: pd.DataFrame) -> np.ndarray:
    """Restrictions under which every spline term reduces to a straight line in its variable.

    The spline basis B and the intercept span the linear function: B c = x + const. The spline is linear when its
    coefficients are proportional to c; R holds the directions orthogonal to c, so R b = 0 is the linear model."""
    names = list(f.result.params.index)
    X = f.result.model.exog
    rows = []
    for v in ("market_leverage", "cash_flow_coverage", "roa", "working_capital"):
        idx = [i for i, n in enumerate(names) if n.startswith(f"ncs({v},")]
        B = X[:, idx]
        c = np.linalg.lstsq(np.column_stack([B, np.ones(len(B))]), df[v].to_numpy(float), rcond=None)[0][:-1]
        keep = c[:, None] / np.linalg.norm(c)
        comp = np.linalg.svd(np.eye(len(idx)) - keep @ keep.T)[0][:, : len(idx) - 1]
        for col in comp.T:
            row = np.zeros(len(names))
            row[idx] = col
            rows.append(row)
    return np.array(rows)


def nested_tests(df: pd.DataFrame, year_effects: bool = False) -> pd.DataFrame:
    """Firm-clustered Wald tests for each block, optionally with year fixed effects in every model."""
    extra = " + C(year)" if year_effects else ""
    rows = []
    big = fit(df, SPECS["nonlinear"] + extra)
    W, dof, p = wald(big.result, _linearity_restrictions(big, df))
    rows.append({"test": "splines vs linear", "year_effects": year_effects, "wald": W, "dof": dof, "p": p})
    blocks = [("erosion", "nonlinear_erosion", EROSION), ("maturity", "nonlinear_erosion_maturity", MATURITY), ("zombie", "nonlinear_erosion_maturity_zombie", "zombie")]
    for label, spec, terms in blocks:
        f = fit(df, SPECS[spec] + extra)
        names = list(f.result.params.index)
        W, dof, p = wald(f.result, _selector(names, [t.strip() for t in terms.split("+")]))
        rows.append({"test": f"+ {label}", "year_effects": year_effects, "wald": W, "dof": dof, "p": p})
    return pd.DataFrame(rows)


def _block_bootstrap_scores(test: pd.DataFrame, preds: dict[str, np.ndarray], reference: str, reps: int, seed: int = 0) -> pd.DataFrame:
    """Firm-block bootstrap of out-of-sample AUC and log loss, and of their differences to the reference model."""
    rng = np.random.default_rng(seed)
    y = test[TARGET].to_numpy(float)
    by_firm = list(test.groupby("firm").indices.values())
    draws = {m: [] for m in preds}
    for _ in range(reps):
        idx = np.concatenate([by_firm[i] for i in rng.integers(0, len(by_firm), len(by_firm))])
        if y[idx].sum() == 0:
            continue
        for m, p in preds.items():
            draws[m].append((roc_auc_score(y[idx], p[idx]), log_loss(y[idx], p[idx])))
    rows = []
    ref = np.array(draws[reference])
    for m in preds:
        d = np.array(draws[m])
        rows.append(
            {
                "model": m,
                "auc_lo": float(np.quantile(d[:, 0], 0.05)),
                "auc_hi": float(np.quantile(d[:, 0], 0.95)),
                f"d_auc_vs_{reference}_lo": float(np.quantile(d[:, 0] - ref[:, 0], 0.05)),
                f"d_auc_vs_{reference}_hi": float(np.quantile(d[:, 0] - ref[:, 0], 0.95)),
                f"share_auc_above_{reference}": float(np.mean(d[:, 0] > ref[:, 0])),
                f"share_log_loss_below_{reference}": float(np.mean(d[:, 1] < ref[:, 1])),
            }
        )
    return pd.DataFrame(rows)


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
