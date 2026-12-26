# Who should get the promotion?

[الدليل العربي لاختيار المنهج](METHOD_AR.md) · [Study code](study.py) · [Results](results) · [Tests](test_study.py)

**Decision: skip the broad campaign. Test a limited audience before scaling.** In 41,650 held-out records, promoting to everyone increased purchases by 0.96 percentage points (95% CI 0.75–1.16). Each contact costs $0.15. Even counting the full $10 selling price, we need 1.50 points to break even.

![Incremental revenue after contact cost with 95% confidence intervals](results/decision.svg)

| Rule | Contacts | Estimated change per 1,000 eligible | 95% interval |
|---|---:|---:|---:|
| No send | 0 | $0 | Reference |
| Send to all | 41,650 | −$54.07 | −$74.53 to −$33.61 |
| Top quarter by purchase probability with offer | 10,412 | +$12.41 | −$0.17 to +$25.00 |
| Top quarter by predicted incremental purchases | 10,412 | +$10.80 | −$1.51 to +$23.11 |

The two targeting rules have the same budget. Their paired difference (uplift minus response) is −$1.61 per 1,000, with a 95% interval of −$6.55 to +$3.32. Neither rule clearly beats doing nothing. These are offline estimates of revenue less contact costs. Product and operating costs are unavailable.

## Reproduce

Use Python 3.12 in this directory. The first run downloads the official CSVs and verifies SHA-256. Later runs reuse the local cache.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. All tables and the SVG regenerate in [results](results).

## Evidence and method

[Udacity Starbucks exercise](https://github.com/udacity/DSND_Term2/tree/master/portfolio_exercises/Experiments) · [Training data](https://raw.githubusercontent.com/udacity/DSND_Term2/master/portfolio_exercises/Experiments/data/training.csv) · [Test data](https://raw.githubusercontent.com/udacity/DSND_Term2/master/portfolio_exercises/Experiments/data/Test.csv)

Educational benchmark with anonymous features. Provenance does not establish live Starbucks operating results. One row per ID, 84,534 training and 41,650 test, disjoint IDs. The analysis assumes 1:1 random assignment in both splits, pre-treatment features, consistent measurement and no spillovers. Aggregate outcomes were inspected during source checks. Models fit only on training records. This is an exploratory evaluation without preregistration.

1. **Describe and diagnose.** [Counts and rates](results/experiment.csv) use each arm's own denominator. Maximum absolute training [standardized mean difference](results/balance.csv) is 0.015. Balance cannot prove randomization. In [exploratory training cuts](results/segments.csv), lift is −0.03 points for V4=1 and +1.41 for V4=2. Anonymous variables prevent attribution to a specific business mechanism. Segment intervals are unadjusted for multiple comparisons.
2. **Predict.** Two histogram gradient boosting models estimate purchase with and without contact from V1–V7, excluding assignment, ID and outcome. [Holdout metrics](results/prediction.csv) include ROC AUC, average precision and Brier score by arm. Control AUC of 0.507 is close to chance. Subtracting this noisy baseline can hurt ranking.
3. **Estimate effects.** Use the raw difference in rates and a two-sample normal interval for the A/B test. For comparing [policies](results/policies.csv), use an augmented inverse-probability score per test row. With treatment T, purchase Y and predictions p1 and p0, score = p1 − p0 + 2T(Y − p1) − 2(1 − T)(Y − p0). This explains the small difference between raw and adjusted estimates.
4. **Allocate.** A 25% contact cap is an illustrative constraint. Under equal costs, sort by predicted incremental value and take positive values up to capacity. At $10 this fills all 10,412 slots. The [budget curve](results/curve.csv) forces each quota, while [sensitivity](results/sensitivity.csv) allows unused capacity. With only $5 contribution per sale, 481 contacts clear the predicted threshold and the estimated gain disappears. Avoid selecting the best test-set quota.
5. **Evaluate.** Average the contact indicator times (value × score − cost) across everyone eligible, then multiply by 1,000. [Paired contrasts](results/paired.csv) subtract policies on the same people. Intervals use ±1.96 standard errors conditional on fitted rules and observed cutoffs. They omit retraining, cutoff uncertainty and drift.

## Next experiment

Freeze one rule in advance. Within its selected audience randomize contact versus silence 1:1 and measure purchases over a fixed window. At a $10 contribution, proceed only if the lower 95% bound on lift exceeds 1.5 points. A [planning calculation](results/pilot.csv) uses 0.756% control conversion, 2.256% at break-even and 2.756% under the alternative. Approximate requirement at 80% power and two-sided 5% significance is 9,718 selected customers per arm. Recalculate using the selected audience's baseline and actual contribution before launch. Monitor opt-outs, contact delivery and assignment balance. No follow-up campaign was run.
