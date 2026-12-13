# nonlinear-credit-risk: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Origin: from physical analogies to finance](#origin-from-physical-analogies-to-finance) · [Review of the original simulation](#review-of-the-original-simulation) · [Part 1. Empirical evidence](#part-1-empirical-evidence) · [Part 2. Structural simulation](#part-2-structural-simulation) · [Usage](#usage) · [Limitations](#limitations) · [References](#references)

Does corporate default risk rise smoothly with leverage, or does it jump once a firm crosses a threshold? Does slow
erosion of the balance sheet matter beyond its current state? Do short-term funding and maturity mismatch create
sudden liquidity failures that solvency ratios do not show?

This repository answers these questions in two parts:

1. **Empirical**: discrete-time hazard models (Shumway 2001) for 48,429 firm-years of US listed companies, 1999-2018,
   comparing linear and nonlinear specifications out of sample, estimating leverage and coverage thresholds, and
   testing whether erosion, short-term funding and "zombie" status add information.
2. **Simulation**: a small structural model of a firm with a capital buffer, fixed charges, cumulative damage to
   earning capacity, short-term funding that can run, and a default intensity that rises near the coverage threshold.
   It shows where the nonlinearities come from and how much a valuation that ignores default overstates equity value.

## Origin: from physical analogies to finance

The project started from a note and a simulation that described the balance sheet with engineering analogies
(material fatigue, Euler buckling, quantum tunnelling, bending stiffness). Each analogy has a standard counterpart in
credit-risk theory, which is what this repository uses:

| original term | used here | literature |
|---|---|---|
| bending stiffness `EI` | capital buffer (equity cushion) | Leland (1994), Leland and Toft (1996) |
| constant load `q` | fixed charges (debt service) | trade-off theory |
| safety factor `EI / q` | coverage ratio and distance to the default boundary | Merton (1974), Bharath and Shumway (2008) |
| material fatigue, Miner's rule | cumulative erosion of earning capacity after negative shocks, with recovery | Chan, Karceski and Lakonishok (2003) on growth persistence |
| quantum tunnelling | default intensity that rises as coverage approaches one (jump to default under incomplete information) | Duffie and Lando (2001), Duffie, Saita and Wang (2007) |
| zombie company | unprofitable firm with low market valuation | Caballero, Hoshi and Kashyap (2008), Banerjee and Hofmann (2018, 2022) |
| Euler buckling of a column | liquidity run on short-term funding against liquid resources, with fire-sale and interest-rate haircuts | Diamond and Dybvig (1983), He and Xiong (2012), Jiang, Matvos, Piskorski and Seru (2024) |
| support coefficient `K` (too big to fail) | access to committed lines or a lender of last resort | |

## Review of the original simulation

The original Monte Carlo (`QuantumGordonModel`) had several problems that changed its conclusions:

- **The maturity mismatch had no effect.** The liquidity shock was drawn as lognormal with median `0.1 * P_cr` and
  compared with `P_cr`, so the probability of a liquidity failure was `P(Z > ln(10) / 0.9) = 0.53%` per quarter
  whatever the maturity gap `L` and the support coefficient `K`. Running the original code with 400 seeds gives
  identical default causes for `L = 2, 5, 6.5` and almost identical for `L = 10`; `L` only matters at `L = 20`, where a
  floor in the code takes over.
- **Every firm defaulted.** Damage accumulated and never recovered, so in the default calibration 100% of 400 paths
  defaulted within 120 quarters (89% through the "tunnelling" channel). A model in which default is certain cannot say
  which balance sheets are fragile.
- **A safe firm still had a material default hazard.** With a safety factor of 3.75 the tunnelling probability
  `exp(-2 (SF - 1))` was 0.4% per quarter, about 1.6% a year, the level of a low-grade high-yield issuer.
- **Stock and flow were mixed.** The safety factor divided a stock (capital) by a flow (load per period).
- **The valuation ignored default.** The Gordon price `D (1 + g) / (k - g)` used the current growth rate as if it
  lasted forever and did not discount for the probability of default that the same model simulated. The cost of
  equity was floored at `g + 0.001`, so the price could explode as growth approached the discount rate.
- **The critical shock `EI / (K L)^2` has no economic derivation.** The inverse square of the maturity gap is borrowed
  from the buckling formula. In finance the size of the run a firm can absorb depends on liquid assets, the share of
  funding that can leave, and the haircut on assets that must be sold, which grows with their duration when rates move.

## Part 1. Empirical evidence

### Data

The public American bankruptcy dataset of Lombardo et al. (2022): 78,682 firm-years for 8,971 anonymized NYSE and
NASDAQ companies, 1999-2018, 18 Compustat accounting items, and a label for firms that filed under Chapter 7 or
Chapter 11 (CC BY 4.0, downloaded at run time from a pinned commit and verified with SHA-256). The label is constant
within a firm, so the event used here is the last fiscal year of a failed firm (`default_next_year = 1`); all other
firm-years are at risk with no event, as in a discrete-time hazard model.

**The published CSV has a scale error.** About 70% of cells lost their decimal point (a value of 511.267 million
appears as 511267). The error hits values that were written with exactly three decimals, so in firms that report
fractional values an integer whose last digit is not zero is a corrupted cell. Dividing those cells by 1,000 restores
the accounting identities:

| identity | raw file | repaired |
|---|---|---|
| gross profit = revenue - cost of goods sold | 56.0% | 96.8% |
| EBITDA = EBIT + depreciation | 55.5% | 96.7% |
| operating expenses = revenue - EBITDA | 56.6% | 96.9% |
| current assets <= total assets | 85.2% | 99.0% |
| current liabilities <= total liabilities | 87.1% | 99.0% |

Firm-years that still violate an identity (5,410, including 31 default years) are excluded. Features that use three
years of history leave 48,429 firm-years, 6,415 firms and 485 defaults from 2002 to 2018.

### Variables

| group | variables |
|---|---|
| levels | market leverage `TL / (TL + MV)`, cash-flow coverage `EBITDA / TL`, ROA, working capital / assets, log assets, log market-to-book |
| erosion | 3-year change in coverage, number of operating-loss years in the last 3, drawdown of the book equity ratio from its 3-year high |
| maturity | short-term share of liabilities `CL / TL`, quick-funding gap `(CL - (CA - inventory)) / TA`, short-term share x leverage |
| zombie | operating loss in each of the last 3 years and market-to-book below the yearly median (a proxy, since interest expense is not in the data) |
| static ratios | Debt / EBITDA and the current ratio, the "ratio scorecard" the original note criticized |

### Models

Logit hazard models estimated on 2002-2011 and evaluated on 2012-2018 (16,571 firm-years, 171 defaults). Nonlinear
terms are natural cubic splines with 4 degrees of freedom. Nested models are compared on the full sample with Wald
tests on firm-clustered standard errors, because the firm-years of one firm are not independent (plain likelihood
ratios are kept in `results/model_comparison.csv`); `results/nested_tests.csv` repeats the tests with year fixed
effects. Out-of-sample intervals come from 500 firm-block bootstrap draws of the test years. Standard errors in the
effect table are clustered by firm. A gradient-boosting classifier on the same variables is a flexible benchmark.

### Results

| model | parameters | Wald vs previous (firm-clustered) | log loss | AUC | AUC vs linear, 90% interval | Brier | defaults in top decile |
|---|---|---|---|---|---|---|---|
| ratio scorecard (Debt/EBITDA, current ratio) | 3 | | 0.0525 | 0.797 | -0.123 to -0.071 | 0.0101 | 33% |
| linear levels | 7 | | 0.0442 | 0.895 | | 0.0097 | 70% |
| **splines on levels** | 15 | 134.6 (p < 0.001) | **0.0428** | **0.907** | +0.003 to +0.021 | 0.0095 | 71% |
| + erosion | 18 | 8.5 (p = 0.036) | 0.0428 | 0.907 | +0.003 to +0.021 | 0.0095 | 71% |
| + maturity | 21 | 25.0 (p < 0.001) | 0.0429 | 0.904 | +0.000 to +0.019 | 0.0095 | 71% |
| + zombie | 22 | 1.6 (p = 0.21) | 0.0429 | 0.905 | +0.001 to +0.020 | 0.0095 | 72% |
| gradient boosting | | | 0.0428 | 0.899 | -0.015 to +0.024 | 0.0094 | 68% |

![Default probability against leverage and coverage](results/pd_curves.png)

- **Static ratios are weak.** Debt/EBITDA and the current ratio reach an AUC of 0.80 and catch a third of the defaults
  in the riskiest decile. Market leverage and cash-flow coverage, even in a linear logit, catch 70%.
- **Default risk is nonlinear.** Splines improve the likelihood by 64 points for 8 extra parameters (firm-clustered
  Wald 134.6, also with year fixed effects) and improve every out-of-sample score; the AUC gain over the linear model
  stays positive in the firm-block bootstrap (90% interval +0.003 to +0.021), while that of gradient boosting does not. They match gradient boosting on log loss and beat it on AUC. The observed default rate is
  flat at 0.2-0.3% for market leverage up to 0.3 and then roughly doubles with every further 0.1: 0.9% at 0.5-0.6,
  2.7% at 0.7-0.8 and 10.3% above 0.9. For cash-flow coverage the rate is 2.4-2.6% when EBITDA covers less than 10% of
  liabilities and falls to 0.7% at 10-20% and 0.1% above 30%. Firms with deeply negative EBITDA default slightly less
  often (1.8%) than firms just below zero, because many of them are young, equity-funded firms with little debt.
- **But there is no sharp threshold.** A hinge at market leverage 0.45 raises the slope of the log-odds from 2.4 to
  6.0, yet the 90% firm-block bootstrap band for the kink runs from 0.03 to 0.63. For coverage the best kink is at
  -0.27, below which the curve flattens, with a band from -0.57 to 0.36. (The upturn of the spline curve at high
  coverage is a tail artifact: few firms and almost no defaults lie there.) The data show a smooth, convex acceleration, not a cliff. The default probability is
  convex in the balance sheet, so linear ratio cut-offs understate risk at the top and overstate it in the middle.
- **Erosion adds little once the current state is known.** The three erosion variables are jointly significant at
  5% in sample (firm-clustered Wald 8.5, p = 0.036; 10.3, p = 0.016, with year fixed effects) but individually insignificant with firm-clustered errors and add nothing out of sample. The
  history of a firm is mostly already in its current leverage, coverage and market valuation, consistent with Shumway
  (2001) and Campbell, Hilscher and Szilagyi (2008).
- **Short-term funding gaps matter, but only through the quick-funding gap.** A quick-funding gap larger by 10% of
  total assets raises the odds of default by about 12% (coefficient 1.16 per unit, z = 4.8).
  The short-term share of liabilities and its interaction with leverage are not significant, and the maturity block
  does not improve the out-of-sample scores. For non-financial firms in annual data the rollover channel of He and
  Xiong (2012) is visible but small.
- **Zombies default more, but not because they are zombies.** Their raw default rate is 2.7% against 0.8%, but once
  leverage, coverage, profitability and valuation are controlled for, the zombie indicator is insignificant
  (odds ratio 1.24, p = 0.21).

## Part 2. Structural simulation

### Model

Quarterly, 40 quarters, 20,000 paths. A firm with assets of 100 and leverage `L` has operating cash flow
`c_t * CF * (1 + g)^t + sigma * (1 + g)^t * z_t` with Student-t shocks, fixed charges `F` proportional to its
liabilities, and a payout ratio. Four mechanisms are added:

- **Cumulative erosion with recovery**: earning capacity `c_t` falls by `delta * max(-z_t, 0)` after negative shocks
  and recovers at rate `rho` toward one. Bad quarters leave a lasting mark, but the damage is not permanent.
- **Solvency default**: equity, accumulated from retained earnings, falls to zero.
- **Liquidity run**: a share of short-term funding is withdrawn each quarter, small in normal times
  (Beta(1, 30)) and large in a run (Beta(2, 2)). The probability of a run rises exponentially as the equity buffer
  falls below its initial level. Available liquidity is cash plus the part of other assets that can be sold within a
  quarter, after a haircut equal to a fire-sale discount plus `asset duration x |rate shock|`. Default occurs when
  withdrawals exceed available liquidity.
- **Distress intensity**: an extra default hazard `h0 exp(-lambda (coverage - 1))` that captures defaults which
  accounting data do not anticipate (Duffie and Lando 2001). It is small for healthy firms (0.2% per quarter at
  coverage 1, much less above).

The equity value is the expected discounted dividend stream until default plus a terminal value. The same model with
default switched off gives the value a DCF would assign if it ignored default.

### Results

![Simulated default probability, funding structure and value](results/simulation.png)

| book leverage | coverage | 1-year PD | 10-year PD | share of 10y PD from runs | value lost to default risk |
|---|---|---|---|---|---|
| 0.40 | 3.00 | 0.00% | 0.1% | 0% | 0.1% |
| 0.60 | 2.00 | 0.10% | 1.2% | 15% | 0.9% |
| 0.70 | 1.71 | 0.64% | 4.4% | 56% | 3.2% |
| 0.80 | 1.50 | 1.54% | 12.4% | 68% | 8.7% |
| 0.90 | 1.33 | 3.06% | 30.6% | 44% | 19.2% |
| 0.95 | 1.26 | 8.63% | 52.2% | 23% | 35.2% |

| short-term share of liabilities (leverage 0.6) | 0.1-0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| 10-year PD | 1.0% | 1.2% | 4.3% | 10.7% | 16.8% | 24.9% |

- The default probability is convex in leverage, like the empirical curve: it rises from 0.1% to 1.2% between
  leverage 0.4 and 0.6 and from 12% to 52% between 0.8 and 0.95.
- Runs dominate in the middle of the leverage range, solvency defaults at the top. A highly levered firm often
  exhausts its equity before a run can happen.
- Short-term funding has a genuine threshold: nothing happens while withdrawals can be met from liquid resources
  (short-term share up to 0.3-0.4), then the 10-year PD jumps from 1.2% to 4.3% and 10.7% at 0.5 and 0.6. This is the
  economic content of the original buckling analogy. The cliff comes from liquid resources being smaller than the
  runnable funding, not from the square of the maturity gap.
- Longer asset duration raises run risk convexly: the 10-year PD goes from 1.1% at duration 1 to 1.8% at 15 and 2.6% at
  20. Interest-rate losses on long assets cut the liquidity a firm can raise in a run, the mechanism that Jiang,
  Matvos, Piskorski and Seru (2024) document for Silicon Valley Bank and other US banks in 2023.
- A DCF that ignores default overstates equity by less than 1% up to leverage 0.6, but by 9% at 0.8 and 19% at 0.9.

## Usage

```bash
pip install -e .                       # or pip install -r requirements-lock.txt for the tested versions
nlcredit download
nlcredit empirical                     # hazard models, thresholds with 100 bootstrap draws, about 9 minutes
nlcredit simulate                      # structural simulation, about 1 minute
nlcredit summary                       # results/summary.md
pytest
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, statsmodels 0.15, scikit-learn 1.9, matplotlib 3.11.

## Limitations

- The dataset is anonymized and has no stock returns, equity volatility or interest expense, so Merton distance to
  default and interest coverage cannot be computed. Market leverage and EBITDA / liabilities are proxies, and the
  zombie definition uses operating losses instead of an interest coverage ratio below one.
- Bankruptcy filings only. Distressed exchanges, delistings for performance and mergers of distressed firms are
  treated as survivals or censoring, which understates distress.
- The repair of the scale error is a rule plus identity checks, not a re-download from Compustat; 7% of firm-years
  are excluded as inconsistent.
- Annual data cannot capture rollover crises that unfold within weeks, and non-financial firms are not banks.
  The maturity variables (current liabilities and quick assets) are coarse measures of rollover exposure.
- The simulation is calibrated for illustration, not estimated. Its numbers show mechanisms, not predictions for any
  firm. The run probability and liquidity haircuts are reduced-form assumptions.
- Firm-level clustering handles repeated observations of the same firm. Common shocks within a year are checked with
  year fixed effects, which leave every block test unchanged, but the out-of-sample models have no time effects.

## References

- Merton R. (1974), On the pricing of corporate debt: the risk structure of interest rates, Journal of Finance 29.
- Diamond D., Dybvig P. (1983), Bank runs, deposit insurance, and liquidity, Journal of Political Economy 91.
- Leland H. (1994), Corporate debt value, bond covenants, and optimal capital structure, Journal of Finance 49(4).
- Leland H., Toft K. (1996), Optimal capital structure, endogenous bankruptcy, and the term structure of credit
  spreads, Journal of Finance 51(3).
- Shumway T. (2001), Forecasting bankruptcy more accurately: a simple hazard model, Journal of Business 74(1).
- Duffie D., Lando D. (2001), Term structures of credit spreads with incomplete accounting information,
  Econometrica 69(3).
- Chan L., Karceski J., Lakonishok J. (2003), The level and persistence of growth rates, Journal of Finance 58(2).
- Duffie D., Saita L., Wang K. (2007), Multi-period corporate default prediction with stochastic covariates,
  Journal of Financial Economics 83.
- Caballero R., Hoshi T., Kashyap A. (2008), Zombie lending and depressed restructuring in Japan, American Economic
  Review 98(5).
- Bharath S., Shumway T. (2008), Forecasting default with the Merton distance to default model, Review of Financial
  Studies 21(3).
- Campbell J., Hilscher J., Szilagyi J. (2008), In search of distress risk, Journal of Finance 63(6).
- He Z., Xiong W. (2012), Rollover risk and credit risk, Journal of Finance 67(2).
- Gopalan R., Song F., Yerramilli V. (2014), Debt maturity structure and credit quality, Journal of Financial and
  Quantitative Analysis 49.
- Banerjee R., Hofmann B. (2018), The rise of zombie firms: causes and consequences, BIS Quarterly Review, SSRN 3288098;
  (2022) Corporate zombies: anatomy and life cycle, BIS Working Paper 882.
- Lombardo G., Pellegrino M., Adosoglou G., Cagnoni S., Pardalos P., Poggi A. (2022), Machine learning for bankruptcy
  prediction in the American stock market: dataset and benchmarks, Future Internet 14(8), 244.
- Jiang E., Matvos G., Piskorski T., Seru A. (2024), Monetary tightening and U.S. bank fragility in 2023:
  mark-to-market losses and uninsured depositor runs?, Journal of Financial Economics 159 (NBER WP 31048).
