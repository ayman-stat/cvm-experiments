# Who should get the promotion?

**Don't send it to everyone. Send it to two customer groups, 39% of the base, and only if a sale earns more than about $7.33 in profit.**

A retailer ran a randomised test of a promotion. Each contact costs $0.15 and a sale brings in $10, so a contact has to add 1.5 purchases per 100 customers to pay for itself. On average it added 0.96, which means the full campaign loses money. In two groups it added 2.05 points (95% interval 1.64 to 2.45), and contacting only those groups pays.

![Net revenue of each way to choose customers, with 95% intervals](figures/decision.png)

[Notebook with the full analysis](promotion_policy.ipynb) · [Arabic guide to choosing the method (بالعربي)](METHOD_AR.md) · [Results](results)

## Results on 41,650 test customers

| Who gets it | Customers contacted | Revenue minus contact cost per 1,000 customers (95% interval) |
|---|---:|---:|
| Send to everyone | 41,650 | −$54 (−$75 to −$34) |
| Same number of random customers | 16,103 | −$21 (−$29 to −$13) |
| Boosting uplift model | 13,951 | $13 (−$1 to $28) |
| Logistic uplift model | 11,697 | $13 ($0 to $27) |
| Same number of most likely buyers | 16,103 | $17 ($2 to $33) |
| **Two groups (the rule)** | 16,103 | **$21 ($6 to $37)** |

The rule is: contact customers with V4 = 2 and V5 = 1 or 3. It clearly beats sending to everyone and choosing at random. Its lead over the models is mostly within noise, so I keep it because it is as good and far simpler: one sentence, no scoring service, easy to check.

## How the rule was chosen

1. **Check the experiment.** Group sizes fit a 50/50 split (p = 0.50 in training, 0.45 in test), and a joint test finds no difference between the groups before the promotion (p = 0.56 and 0.77).
2. **Compare rules on training data only.** The candidates were a segment rule, a logistic uplift model and a boosting uplift model, valued by five-fold cross-validation repeated four times. The segment search is repeated inside every fold, so it gets no credit for fitting noise. The same two groups won in 18 of 20 folds.
3. **Take the simplest rule that is not clearly worse than the best.** Segment rule $21, logistic $21, boosting $16 per 1,000.
4. **Read the test set.** The value is the average of a doubly robust score, using the known 50/50 assignment.

![Extra purchases by customer group, training and test](figures/segments.png)

## What could change the decision

**Profit per sale.** The exercise gives a $10 price, not a margin. The rule breaks even at $7.33 of profit per sale (95% interval $6.12 to $9.12). At $6 it clearly loses money.

![Value of the rule by profit per sale](figures/profit.png)

**A new test.** If the profit is high enough, run a fresh test on the two groups only, half contacted and half not. At $10 per sale that needs at least 8,879 customers per group for 80% power; at $9 it needs 18,346.

## Limits

- V1 to V7 are anonymous. The data shows who responds, not why.
- An earlier version of this study had already looked at the test set. This rule was chosen on training data only, but a new experiment is the only fully fresh check.
- One product and one campaign with no dates. Repeat purchases, opt-outs and later effects are not recorded.
- The intervals treat the rule as fixed and do not cover changes in customers over time.

## Run it

Python 3.12. The first run downloads the two files and checks their SHA-256 hashes.

```bash
cd promotion-policy
pip install -r requirements.txt
python study.py                      # about 40 seconds, writes results/
jupytext --to ipynb promotion_policy.py && jupyter nbconvert --execute --inplace promotion_policy.ipynb
pytest ../tests/test_promotion_policy.py
```

| File | What it holds |
|---|---|
| [promo.py](promo.py) | Data checks, effects, targeting rules, policy value, sample size |
| [study.py](study.py) | Cross-validation, test-set evaluation, result tables |
| [promotion_policy.py](promotion_policy.py) | Source of the notebook |
| [tests](../tests/test_promotion_policy.py) | Statistics proven by simulation; README numbers checked against the results |

## Data

[Udacity portfolio exercise](https://github.com/udacity/DSND_Term2/tree/master/portfolio_exercises/Experiments), described there as a take-home assignment Starbucks gave to job candidates. Nothing shows that it holds real sales, so read it as a benchmark and not as Starbucks results. The source repository has an MIT licence file, while its README states CC BY-NC-ND 4.0. Because the two disagree, no source data is copied here: the code downloads it, and this repository holds only summary tables.
