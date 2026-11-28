from dataclasses import replace

import numpy as np

from nlcredit import simulation as sim


def test_default_probability_is_convex_in_leverage():
    grid = sim.leverage_grid(sim.Firm(), [0.4, 0.6, 0.8, 0.9], paths=4000)
    pd10 = grid.pd_10y.to_numpy()
    assert np.all(np.diff(pd10) > 0)
    assert pd10[3] - pd10[2] > pd10[1] - pd10[0]


def test_short_term_funding_matters_only_beyond_liquidity():
    base = sim.Firm()
    low = sim.simulate(replace(base, short_term_share=0.1), paths=4000).cause_shares(40)["liquidity_run"]
    high = sim.simulate(replace(base, short_term_share=0.9), paths=4000).cause_shares(40)["liquidity_run"]
    assert low < 0.001
    assert high > 0.05


def test_duration_raises_run_risk():
    base = replace(sim.Firm(), short_term_share=0.5)
    short = sim.simulate(replace(base, asset_duration=1.0), paths=6000).cause_shares(40)["liquidity_run"]
    long = sim.simulate(replace(base, asset_duration=20.0), paths=6000).cause_shares(40)["liquidity_run"]
    assert long > short


def test_capacity_damage_is_not_absorbing():
    firm = replace(sim.Firm(), use_runs=False, use_intensity=False, damage=0.2, recovery=0.1)
    paths = sim.simulate(firm, quarters=80, paths=2000)
    end = paths.capacity[:, -1]
    assert 0.5 < end.mean() < 1.0
    assert end.max() > 0.85
    no_damage = sim.simulate(replace(firm, damage=0.0, cash_flow_vol=0.0), quarters=20, paths=10)
    assert np.allclose(no_damage.capacity, 1.0) and np.isinf(no_damage.default_time).all()


def test_default_adjusted_value_below_no_default_value():
    firm = replace(sim.Firm(), equity=15.0, fixed_charges=2.0)
    p = sim.simulate(firm, paths=4000)
    assert sim.equity_value(firm, p) < sim.no_default_value(firm, paths=4000)


def test_runs_disabled_removes_liquidity_defaults():
    firm = replace(sim.Firm(), short_term_share=0.9, use_runs=False)
    assert sim.simulate(firm, paths=3000).cause_shares(40)["liquidity_run"] == 0.0
