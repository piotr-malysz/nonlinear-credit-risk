from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

CAUSES = ("solvency", "liquidity_run", "distress_intensity")


@dataclass(frozen=True)
class Firm:
    equity: float = 40.0
    assets: float = 100.0
    cash_flow: float = 3.0
    cash_flow_vol: float = 2.0
    tail_dof: float = 4.0
    fixed_charges: float = 1.5
    payout_ratio: float = 0.5
    damage: float = 0.04
    recovery: float = 0.05
    growth: float = 0.01
    short_term_share: float = 0.4
    liquid_share: float = 0.08
    asset_duration: float = 5.0
    rate_vol: float = 0.01
    fire_sale_discount: float = 0.1
    sellable_share: float = 0.2
    run_base: float = 0.02
    run_sensitivity: float = 8.0
    intensity_base: float = 0.002
    intensity_slope: float = 2.0
    discount_rate: float = 0.02
    use_runs: bool = True
    use_intensity: bool = True
    allow_default: bool = True

    @property
    def liabilities(self) -> float:
        return self.assets - self.equity

    @property
    def coverage(self) -> float:
        return self.cash_flow / self.fixed_charges


@dataclass
class Paths:
    default_time: np.ndarray
    cause: np.ndarray
    dividends: np.ndarray
    equity: np.ndarray
    capacity: np.ndarray

    def default_probability(self, horizon: int) -> float:
        return float(np.mean(self.default_time <= horizon))

    def cause_shares(self, horizon: int) -> dict:
        hit = self.default_time <= horizon
        return {c: float(np.mean(hit & (self.cause == k))) for k, c in enumerate(CAUSES)}


def simulate(firm: Firm, quarters: int = 40, paths: int = 20000, seed: int = 0) -> Paths:
    rng = np.random.default_rng(seed)
    scale = np.sqrt((firm.tail_dof - 2.0) / firm.tail_dof)
    equity = np.full(paths, firm.equity)
    capacity = np.ones(paths)
    alive = np.ones(paths, bool)
    default_time = np.full(paths, np.inf)
    cause = np.full(paths, -1)
    dividends = np.zeros((paths, quarters))
    equity_path = np.zeros((paths, quarters))
    capacity_path = np.zeros((paths, quarters))
    liabilities = firm.liabilities
    for t in range(quarters):
        z = rng.standard_t(firm.tail_dof, paths) * scale
        trend = (1.0 + firm.growth) ** t
        cash = capacity * firm.cash_flow * trend + firm.cash_flow_vol * trend * z
        capacity = np.clip(capacity + firm.recovery * (1.0 - capacity) - firm.damage * np.maximum(-z, 0.0) * capacity, 0.05, 1.0)
        earnings = cash - firm.fixed_charges
        payout = firm.payout_ratio * np.maximum(earnings, 0.0) * (equity > 0.5 * firm.equity)
        equity = equity + earnings - payout
        solvency = alive & (equity <= 0.0)
        run = np.zeros(paths, bool)
        if firm.use_runs:
            assets = liabilities + np.maximum(equity, 0.0)
            buffer = np.maximum(equity, 0.0) / assets
            run_prob = np.minimum(1.0, firm.run_base * np.exp(firm.run_sensitivity * (firm.equity / firm.assets - buffer)))
            withdrawal = np.where(rng.random(paths) < run_prob, rng.beta(2.0, 2.0, paths), rng.beta(1.0, 30.0, paths)) * firm.short_term_share * liabilities
            rate_shock = np.abs(rng.normal(0.0, firm.rate_vol, paths))
            haircut = np.clip(firm.fire_sale_discount + firm.asset_duration * rate_shock, 0.0, 0.9)
            liquid = firm.liquid_share * assets + (1.0 - firm.liquid_share) * assets * (1.0 - haircut) * firm.sellable_share
            run = alive & ~solvency & (withdrawal > liquid)
        hazard = np.zeros(paths, bool)
        if firm.use_intensity:
            cov = np.maximum(capacity * firm.cash_flow * trend, 1e-9) / firm.fixed_charges
            intensity = firm.intensity_base * np.exp(-firm.intensity_slope * (cov - 1.0))
            hazard = alive & ~solvency & ~run & (rng.random(paths) < 1.0 - np.exp(-intensity))
        if not firm.allow_default:
            solvency = run = hazard = np.zeros(paths, bool)
        for k, hit in enumerate((solvency, run, hazard)):
            new = hit & alive
            default_time[new] = t + 1
            cause[new] = k
            alive &= ~new
        dividends[:, t] = np.where(alive, payout, 0.0)
        equity_path[:, t] = np.where(alive, equity, 0.0)
        capacity_path[:, t] = capacity
    return Paths(default_time, cause, dividends, equity_path, capacity_path)


def equity_value(firm: Firm, paths: Paths, long_run_growth: float = 0.005) -> float:
    q = paths.dividends.shape[1]
    disc = (1.0 + firm.discount_rate) ** -np.arange(1, q + 1)
    alive_end = np.isinf(paths.default_time)
    last = paths.dividends[:, -1]
    spread = max(firm.discount_rate - long_run_growth, 1e-4)
    terminal = np.where(alive_end, last * (1.0 + long_run_growth) / spread, 0.0) * disc[-1]
    return float(np.mean(paths.dividends @ disc + terminal))


def gordon_value(firm: Firm, quarters: int = 40, long_run_growth: float = 0.005) -> float:
    dividend = firm.payout_ratio * max(firm.cash_flow - firm.fixed_charges, 0.0)
    t = np.arange(1, quarters + 1)
    disc = (1.0 + firm.discount_rate) ** -t
    stage = dividend * (1.0 + firm.growth) ** t
    terminal = stage[-1] * (1.0 + long_run_growth) / (firm.discount_rate - long_run_growth) * disc[-1]
    return float(stage @ disc + terminal)


def no_default_value(firm: Firm, quarters: int = 40, paths: int = 20000, seed: int = 0) -> float:
    shadow = replace(firm, allow_default=False)
    return equity_value(shadow, simulate(shadow, quarters, paths, seed))


def sweep(base: Firm, field: str, values, quarters: int = 40, paths: int = 20000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for v in values:
        firm = replace(base, **{field: float(v)})
        p = simulate(firm, quarters, paths, seed)
        rows.append(
            {
                field: float(v),
                "coverage": firm.coverage,
                "leverage": firm.liabilities / firm.assets,
                "pd_1y": p.default_probability(4),
                "pd_5y": p.default_probability(20),
                "pd_10y": p.default_probability(quarters),
                **{f"share_{c}": s for c, s in p.cause_shares(quarters).items()},
                "value_default_adjusted": equity_value(firm, p),
                "value_no_default": no_default_value(firm, quarters, paths, seed),
                "value_gordon": gordon_value(firm, quarters),
            }
        )
    return pd.DataFrame(rows)


def leverage_grid(base: Firm, leverages, quarters: int = 40, paths: int = 20000, seed: int = 0) -> pd.DataFrame:
    rows = []
    rate = base.fixed_charges / base.liabilities
    for lev in leverages:
        liabilities = lev * base.assets
        firm = replace(base, equity=base.assets - liabilities, fixed_charges=rate * liabilities)
        p = simulate(firm, quarters, paths, seed)
        rows.append(
            {
                "leverage": float(lev),
                "coverage": firm.coverage,
                "pd_1y": p.default_probability(4),
                "pd_10y": p.default_probability(quarters),
                **{f"share_{c}": s for c, s in p.cause_shares(quarters).items()},
                "value_default_adjusted": equity_value(firm, p),
                "value_no_default": no_default_value(firm, quarters, paths, seed),
                "value_gordon": gordon_value(firm, quarters),
            }
        )
    return pd.DataFrame(rows)


def funding_grid(base: Firm, leverages, short_shares, quarters: int = 40, paths: int = 10000, seed: int = 0) -> pd.DataFrame:
    rows = []
    rate = base.fixed_charges / base.liabilities
    for lev in leverages:
        for share in short_shares:
            liabilities = lev * base.assets
            firm = replace(base, equity=base.assets - liabilities, fixed_charges=rate * liabilities, short_term_share=float(share))
            p = simulate(firm, quarters, paths, seed)
            rows.append({"leverage": float(lev), "short_term_share": float(share), "pd_10y": p.default_probability(quarters), "run_share": p.cause_shares(quarters)["liquidity_run"]})
    return pd.DataFrame(rows)
