# nonlinear-credit-risk

Does corporate default risk rise smoothly with leverage, or jump once a firm crosses a threshold? Does slow erosion of
the balance sheet matter beyond its current state? Does short-term funding create sudden liquidity failures that
solvency ratios do not show?

**Answer: default risk is convex in leverage and coverage but has no sharp threshold, and erosion and zombie status
add nothing once the current balance sheet is known.** Linear ratio cut-offs understate risk at the top and overstate
it in the middle. In the data short-term funding matters only through the quick-funding gap; in the structural model
it has a genuine cliff once runnable funding exceeds the liquidity a firm can raise.

## Key results

Discrete-time hazard models on 48,429 firm-years of US listed companies (485 defaults), estimated on 2002-2011 and
scored on 2012-2018; a structural simulation of 20,000 paths over 40 quarters.

| Measure | Result |
|---|---|
| Out-of-sample AUC: ratio scorecard (Debt/EBITDA, current ratio) / linear logit / splines | 0.797 / 0.895 / **0.907** |
| Defaults in the riskiest decile: scorecard / splines | 33 % / 71 % |
| Default rate by market leverage: up to 0.3 / 0.5-0.6 / 0.7-0.8 / above 0.9 | 0.2-0.3 % / 0.9 % / 2.7 % / 10.3 % |
| Kink in market leverage: estimate, 90 % bootstrap band | 0.45, band 0.03 to 0.63 (no sharp threshold) |
| Erosion block: in-sample Wald / out of sample | p = 0.036 / no gain |
| Quick-funding gap 10 % of assets larger | about 12 % higher odds of default (z = 4.8) |
| Zombie indicator, with controls | odds ratio 1.24, p = 0.21 |
| Simulation, leverage 0.6: 10-year PD at a short-term share of 0.4 / 0.5 / 0.6 | 1.2 % / 4.3 % / 10.7 % |
| Equity value lost to default risk at leverage 0.6 / 0.8 / 0.9 | 0.9 % / 8.7 % / 19.2 % |

![Default probability against leverage and coverage](results/pd_curves.png)

*Observed default rates and fitted logits against market leverage and cash-flow coverage, with the estimated kink and its 90 % band.*

![Structural simulation](results/simulation.png)

*Structural simulation: 10-year default probability by cause and by short-term funding, and the equity value a no-default DCF overstates.*

## How it was done

- **Data:** the public American bankruptcy dataset of Lombardo et al. (2022), 1999-2018. About 70 % of its cells had
  lost their decimal point; a rule plus accounting-identity checks repairs them, raising the share of rows that satisfy
  the income identities from 55.5-56.6 % to 96.7-96.9 %.
- **Empirical models:** logit hazards with natural cubic splines, Wald tests on firm-clustered errors (also with year
  fixed effects), firm-block bootstrap intervals, gradient boosting as a flexible benchmark.
- **Simulation:** a firm with a capital buffer, fixed charges, erosion of earning capacity with recovery, runnable
  short-term funding with fire-sale and interest-rate haircuts, and a distress intensity near coverage one.
- **Origin:** the project began from engineering analogies (fatigue, buckling, tunnelling), each mapped to its
  standard credit-risk counterpart; the review of the original simulation is in DETAILS.md.

## More

- [DETAILS.md](DETAILS.md): how to install and run it, the analogies and the review of the original model, data
  repair, variables, every result, the simulation tables, limitations and references
- `results/summary.md`: the run's summary

## Data and licence

The Lombardo et al. (2022) dataset (CC BY 4.0) is downloaded at run time from a pinned commit, verified with SHA-256,
into `data/` (ignored by git). The simulation is calibrated for illustration, not estimated. Code: MIT.
