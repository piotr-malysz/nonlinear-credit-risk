import numpy as np
import pandas as pd

from nlcredit import hazard


def _panel(n=40000, threshold=0.6, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "firm": np.repeat(np.arange(n // 4), 4),
            "year": np.tile(np.arange(2005, 2009), n // 4),
            "market_leverage": rng.uniform(0, 1, n),
            "cash_flow_coverage": rng.normal(0.15, 0.2, n),
            "roa": rng.normal(0.0, 0.1, n),
            "working_capital": rng.normal(0.2, 0.2, n),
            "log_size": rng.normal(5, 2, n),
            "market_to_book": rng.normal(0.5, 0.5, n),
        }
    )
    eta = -5.5 + 1.0 * df.market_leverage + 8.0 * np.maximum(df.market_leverage - threshold, 0) - 2.0 * df.cash_flow_coverage
    df["default_next_year"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return df


def test_hinge_profile_finds_threshold():
    df = _panel()
    grid = np.linspace(0.2, 0.9, 15)
    prof = hazard.hinge_profile(df, "market_leverage", grid, "above")
    assert abs(prof.loc[prof.loglik.idxmax(), "tau"] - 0.6) <= 0.1


def test_scores_and_metrics():
    y = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0, 0], float)
    p = np.array([0.1, 0.05, 0.9, 0.2, 0.7, 0.1, 0.05, 0.02, 0.01, 0.03])
    s = hazard.scores(y, p)
    assert s["auc"] == 1.0
    assert 0 < s["log_loss"] < 0.3
    assert s["top_decile_capture"] == 0.5


def test_splines_beat_linear_on_threshold_data():
    df = _panel(seed=1)
    lin = hazard.fit(df, hazard.LINEAR, cluster=False)
    nl = hazard.fit(df, "cr(market_leverage, df=4) + cash_flow_coverage + roa + working_capital + log_size + market_to_book", cluster=False)
    assert 2 * (nl.loglik - lin.loglik) > 10


def test_cluster_robust_fit_runs():
    df = _panel(n=8000, seed=2)
    f = hazard.fit(df, hazard.LINEAR, cluster=True)
    assert np.all(np.isfinite(f.result.bse))


def test_full_rank_spline_matches_patsy_cr():
    df = _panel()
    a = hazard.fit(df, "ncs(market_leverage, df=4) + cash_flow_coverage", cluster=False)
    b = hazard.fit(df, "cr(market_leverage, df=4) + cash_flow_coverage", cluster=False)
    assert np.linalg.matrix_rank(a.result.model.exog) == a.result.model.exog.shape[1]
    assert np.isclose(a.loglik, b.loglik, atol=1e-6)


def test_linearity_wald_detects_kink_and_not_straight_line():
    kinked = hazard.fit(_panel(), hazard.SPECS["nonlinear"])
    assert hazard.wald(kinked.result, hazard._linearity_restrictions(kinked, _panel()))[2] < 0.01
    straight = _panel(threshold=2.0, seed=3)
    f = hazard.fit(straight, hazard.SPECS["nonlinear"])
    W, dof, p = hazard.wald(f.result, hazard._linearity_restrictions(f, straight))
    assert dof == 8 and W >= 0 and p > 0.01
