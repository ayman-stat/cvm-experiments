# CVM Command Centre

**Churn, uplift modelling and experimentation** · CVM / Customer Analytics

[![ci](https://github.com/ayman-stat/cvm-experiments/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/cvm-experiments/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/cvm-command-centre) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which customers are about to lapse, and which e-mail offer, if any, should each one get?

| Dataset | Validation | Headline result |
| :--- | :--- | :--- |
| Online Retail II, 805,830 cleaned order lines | Out-of-time test snapshot (1 Sep 2011) | Regularised logistic AUC 0.770 vs 0.761 for the report benchmark (paired +0.009, 95% CI +0.002 to +0.016) |
| Hillstrom e-mail test, 64,000 customers | Randomised experiment | Personalised offer adds $7 per 1,000 customers over Mens-to-everyone (95% CI -$148 to +$171) |

**Recommendation:** Shadow-score the regularised logistic model for one quarter and promote it over the report benchmark if calibration and segment AUC hold; it matches tuned LightGBM within noise. Send every customer the Mens e-mail and keep a 10% hold-out; the next-best offer shows no clear gain over it.

> **Evidence type: public data.** UCI Online Retail II (a UK online retailer, Dec 2009 - Dec 2011) for churn, and the Hillstrom MineThatData e-mail experiment (64,000 randomised customers) for offer effects. The two datasets are analysed separately. Churn and budget figures are historical backtests with stated assumptions; only the Hillstrom comparisons are randomised estimates. No deployment is claimed.

[![Base health — report preview](docs/img/01-base-health.png)](docs/img/01-base-health.png)

**Explore:** [Promotion targeting study](#promotion-targeting-study) · [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Promotion targeting study

[Who should get the promotion?](promotion-policy/README.md) A second randomised experiment (126,184 customers, Udacity exercise data). Sending a $0.15 promotion to everyone loses $54 per 1,000 customers. A two-field rule that contacts 39% of them earns $21 (95% CI $6 to $37) on held-out customers and matches the uplift models, as long as a sale earns more than about $7.33 in profit. The notebook takes the problem through ten steps, from the decision and the hypotheses to the contact list, the next test and a review of the mistakes.

## Key findings

- The active base fell 42% over the winter, then rebuilt itself on reactivations (2,864 reactivated vs 1,585 new in Dec 2010 - Nov 2011).
- Only 1 in 5 new customers buys again the next month; 18% buy in their 12th month.
- Churn model (report benchmark): out-of-time AUC 0.76 vs 0.71 for recency alone, and the top decile churned at 77%. A regularised logistic challenger reaches 0.77.
- The Mens e-mail lifted two-week spend by $0.77 per customer (p < 0.001): about $16K across 21K treated customers.
- When contacts are capped, the uplift ranking beats a random list on visits at 5-20% of the base (top 10%: +517 extra visits, 90% CI 353 to 685). On spend the gain is noisy (top 10%: $13.1K vs $3.6K, 90% CI of the difference $1.8K to $15.9K) and cannot be told apart from random at 20% or more. A personalised next-best offer is no better than mailing everyone the Mens offer (+$7 per 1,000 customers, 95% CI -$148 to +$171).

## Semantic model and business intelligence

- Customer bridge (opening + new + reactivated - churned = closing) as a waterfall, verified every month.
- DAX user-defined functions for a two-proportion z-test and a Welch test: p-values and confidence intervals live in the model.
- Field parameter for segment uplift; what-if tables for share targeted and contact cost.

## Machine learning

- Churn: the report benchmark is gradient boosting on 13 behavioural features, trained on the Mar and Jun 2011 snapshots, scored on 1 Sep 2011 and judged on the next 90 days. Notebook 02 compares it with a regularised logistic model and tuned LightGBM on the same split.
- Uplift: cross-fitted logistic T-learner on visit uplift (spend is too sparse to rank individuals; tested and documented).
- Policies valued by self-normalised inverse-propensity weighting (Hajek) on the randomised arms, with bootstrap intervals.

## Research workflow

Three notebooks reproduce every model number in this report, then test it ([ds/README](ds/README.md), [model card](ds/model_card.md)):

- [01 EDA](ds/notebooks/01_eda_lifecycle_and_experiment.ipynb): cleaning with row counts, the seasonal churn base rate (42%-67%), label-window sensitivity and randomisation checks.
- [02 Churn model](ds/notebooks/02_churn_model.ipynb): out-of-time champion vs challenger. A regularised logistic (AUC 0.770) and a tuned LightGBM (0.773) beat the report benchmark (0.761); a seasonal calibration fix; a retention budget ranked by margin at risk.
- [03 Uplift and policy](ds/notebooks/03_uplift_and_policy.ipynb): alternative uplift learners, uplift calibration, policy values with paired intervals, and the power analysis for the next test.

## Research evidence

| Calibration | Policy evaluation |
| :---: | :---: |
| [![Calibration](ds/figures/02-calibration.png)](ds/figures/02-calibration.png) | [![Policy evaluation](ds/figures/03-policies.png)](ds/figures/03-policies.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Base health | <img src="docs/img/01-base-health.png" width="420"> |
| 2. Retention & cohorts | <img src="docs/img/02-retention-cohorts.png" width="420"> |
| 3. Churn risk model | <img src="docs/img/03-churn-risk-model.png" width="420"> |
| 4. A/B test readout | <img src="docs/img/04-a-b-test-readout.png" width="420"> |
| 5. Customised offers | <img src="docs/img/05-customised-offers.png" width="420"> |
| 6. Targeting simulator | <img src="docs/img/06-targeting-simulator.png" width="420"> |
| 7. About & method | <img src="docs/img/07-about-method.png" width="420"> |

## Data

- [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): Every transaction of a UK online gift retailer, Dec 2009 - Dec 2011 (805,830 clean order lines). Licence: CC BY 4.0.
- [MineThatData E-Mail Analytics challenge (Kevin Hillstrom, 2008)](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html): 64,000 customers randomised 1/3 each to a Mens e-mail, a Womens e-mail or no e-mail. Licence: no explicit licence; shared publicly by its author for analysis.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licences above. They are not covered by the MIT licence in [LICENSE](LICENSE), which applies to the code.

## Reproduce the report

1. Open `CVMExperiments.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Refresh. The model reads `data/*.csv` straight from this GitHub repo (parameter `DataSource` = GitHub), so no setup or gateway is needed.
3. To rebuild everything from source, download the two datasets above and save them as `.raw/onlineretail/online_retail_II.xlsx` and `.raw/hillstrom/hillstrom.csv` (not committed). Then:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv and ml/metrics.json
python build/model.py         # writes the TMDL semantic model (DataSource = GitHub; add --local to read this checkout's data/ folder)
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Executable ML workflow

The [batch ML workflow](docs/batch-ml.md) implements point-in-time training, temporal holdout evaluation, a versioned JSON logistic model and local customer scoring. It is tested with synthetic data and kept separate from the published Power BI benchmark.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests promotion-policy
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- The two selected datasets cover separate retail populations; every page names its source.
- Two-week test outcomes; long-term effects of the e-mails are not observed.

## Related projects

- [experiment-stats](https://github.com/ayman-stat/experiment-stats): Python package for reading A/B tests and holdouts
- [churn-scoring-service](https://github.com/ayman-stat/churn-scoring-service): a churn model run as a monitored service
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/telecom-churn-value): churn and retention-offer economics
- [Card Portfolio & Risk](https://github.com/ayman-stat/card-portfolio-risk): credit scorecard and fraud review
- [Retail Network Performance](https://github.com/ayman-stat/retail-network): store sales forecasting and promotions
- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/bank-campaign-strategy): call targeting and contact limits
- [Olist Marketplace Performance](https://github.com/ayman-stat/olist-marketplace): late-delivery risk and model drift

---

## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/cvm-command-centre) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
