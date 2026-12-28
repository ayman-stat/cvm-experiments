# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Who should get the promotion?
#
# **Summary.** A retailer can send a promotion that costs \$0.15 per customer, and a sale brings in \$10. In a randomised
# test the promotion raised purchases by about 1 point, but it needs 1.5 points to pay for itself, so sending it to
# everyone loses money. Two customer groups carry most of the effect. A rule that contacts only those groups (39% of
# customers) earned **\$21 per 1,000 customers on data it had never seen (95% interval \$6 to \$37)**. Machine learning
# models did not beat it. The result depends on profit: below about \$7.33 of profit per sale the rule stops paying.
#
# The order of work: look at the data, check the experiment was fair, measure the average effect, find who responds,
# choose a rule on training data only, then read the test set.

# %%
import sys
import warnings
from pathlib import Path

HERE = next(p for p in [Path.cwd(), Path.cwd() / "promotion-policy"] if (p / "promo.py").exists())
sys.path[:0] = [str(HERE), str(HERE.parent / "ds")]
warnings.simplefilter("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import promo
import study
from dskit.style import PALETTE, headline, savefig, set_style

set_style()
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
FIG = HERE / "figures"
train, test = promo.load("training.csv"), promo.load("Test.csv")

# %% [markdown]
# ## 1. The data
#
# One row per customer. `Promotion` was assigned at random, `purchase` says whether they bought the product, and V1 to
# V7 are anonymous customer fields. The file comes already split into training and test.

# %%
print(f"training {len(train):,} customers, test {len(test):,}, shared IDs {len(set(train.ID) & set(test.ID))}")
print(f"purchase rate {train.purchase.mean():.2%} in training, {test.purchase.mean():.2%} in test")
pd.DataFrame({"distinct values": train[promo.FEATURES].nunique(), "min": train[promo.FEATURES].min(),
              "mean": train[promo.FEATURES].mean(), "max": train[promo.FEATURES].max()})

# %% [markdown]
# Purchases are rare, about 1 in 80. Five fields have only 2 to 4 values, so they already define readable customer groups.
# V2 and V3 are numeric. Nobody has published what the fields mean, so this study never gives them business names.

# %% [markdown]
# ## 2. Was the experiment fair?
#
# Two checks before trusting any comparison: the groups should be the planned size, and they should look alike before
# the promotion.

# %%
rows = []
for name, d in (("training", train), ("test", test)):
    smd, joint = promo.balance(d)
    rows.append(dict(split=name, promotion=int(d.t.sum()), no_promotion=int((1 - d.t).sum()), size_check_p=promo.srm_pvalue(d.t),
                     largest_difference_sd=smd.abs().max(), all_fields_check_p=joint))
pd.DataFrame(rows).set_index("split")

# %% [markdown]
# Both pass. The sizes fit a 50/50 split, and the joint test finds no difference between the groups. The checks support
# random assignment; they cannot prove it.

# %% [markdown]
# ## 3. Did it work, and is that enough?

# %%
avg = pd.DataFrame({"training": promo.effect(train), "test": promo.effect(test)}).T
avg[["rate_control", "rate_treated"]] *= 100
print(f"lift needed to pay for a contact: {100 * promo.BREAK_EVEN:.2f} points")
avg[["rate_control", "rate_treated", "lift_pp", "low_pp", "high_pp"]]

# %% [markdown]
# The promotion works: purchases more than double. It still loses money when sent to everyone, because the whole
# interval sits below 1.5 points. So the useful question is not "does it work?" but "for whom does it work well enough?".

# %% [markdown]
# ## 4. Who responds? (training data only)
#
# First each field alone, then the pair that separates customers best.

# %%
single = pd.DataFrame([dict(field=f, value=v, **promo.effect(g)) for f in promo.CATEGORICAL for v, g in train.groupby(f)])
single.set_index(["field", "value"])[["customers", "lift_pp", "low_pp", "high_pp"]]

# %% [markdown]
# V4 matters most: customers with V4 = 1 do not respond at all. V5 is next. The search below tries every pair of the five
# fields and scores each by cross-validation, so a pair cannot win only by fitting noise.

# %%
rule = promo.SegmentRule().fit(train)
print("pair chosen:", rule.pair_, "| groups to contact:", rule.cells_)
pd.Series({" x ".join(k): v for k, v in rule.scores_.items()}, name="$ per 1,000 (cross-validated)").sort_values(ascending=False).to_frame()

# %%
cells = {n: {k: promo.effect(g) for k, g in d.groupby(["V4", "V5"])} for n, d in (("training", train), ("test", test))}
fig, ax = plt.subplots(figsize=(10, 5.4))
keys = sorted(cells["training"], key=lambda k: cells["training"][k]["lift_pp"])
for i, k in enumerate(keys):
    color = PALETTE["teal"] if k in rule.cells_ else PALETTE["grey"]
    for split, dy, face in (("training", 0.14, color), ("test", -0.14, "white")):
        e = cells[split][k]
        ax.plot([e["low_pp"], e["high_pp"]], [i + dy] * 2, color=color, lw=2, zorder=2)
        ax.plot(e["lift_pp"], i + dy, "o", ms=8, mfc=face, mec=color, mew=2, zorder=3)
ax.axvline(1.5, color=PALETTE["ink"], lw=1.2)
ax.text(1.47, 7.45, "pays for the contact →", fontsize=9.5, color=PALETTE["ink"], ha="right", va="center")
ax.set_yticks(range(len(keys)), [f"V4 = {a}, V5 = {b}" for a, b in keys])
ax.set_ylim(-0.7, len(keys) - 0.3)
ax.set_xlabel("Extra purchases per 100 customers contacted (95% interval)")
ax.grid(axis="y", visible=False)
ax.plot([], [], "o", ms=8, color=PALETTE["ink"], label="training (used to choose)")
ax.plot([], [], "o", ms=8, mfc="white", mec=PALETTE["ink"], mew=2, label="test (not used to choose)")
ax.legend(loc="lower right")
headline(ax, "Only two groups respond enough to pay for the contact", "Eight customer groups; the rule contacts the two in teal")
savefig(fig, "segments", str(FIG))
plt.show()

# %% [markdown]
# In both chosen groups the estimated lift is above the line, in training and again in the test set. Taken together their test
# interval clears it (1.64 to 2.45); the V5 = 3 group alone does not quite. The group V4 = 2, V5 = 4 is close to the line but
# small and uncertain, so the rule leaves it out.

# %% [markdown]
# ## 5. Do models do better? (training data only)
#
# Two model families predict each customer's extra purchase rate, and every rule contacts a customer when the predicted gain
# covers the cost. Each rule is fitted on four fifths of the training data and valued on the rest, four times over.
# The decision was fixed in code: **take the simplest rule that is not clearly worse than the best one.**

# %%
metrics, tables = study.run()
print("chosen:", metrics["choice"])
tables["cross_validation"].set_index("rule")

# %% [markdown]
# The segment rule ties with the logistic model and beats boosting. The same two groups were found in most folds, so the rule
# is stable. It also fits in one sentence, needs no scoring service, and anyone can check it.
#
# Why don't the models help? Without a promotion, purchases are close to unpredictable from these fields.

# %%
print({k: round(v, 3) for k, v in metrics["purchase_models"].items()})

# %% [markdown]
# An AUC of 0.51 without the promotion is a coin flip. Subtracting that noise from the other model's prediction blurs the
# ranking rather than sharpening it.

# %% [markdown]
# ## 6. The test set

# %%
p = tables["policies"].copy()
p.set_index("rule")

# %%
show = {"send to everyone": "Send to everyone", "random customers, same size": "Random customers, same number",
        "first version: boosting uplift, top 25%": "Boosting, top 25%", "boosting, two models": "Boosting, own cut-off",
        "logistic, two models": "Logistic, own cut-off", "most likely buyers, same size": "Most likely buyers, same number",
        "segment rule": "Two groups (the rule)"}
q = p.set_index("rule").loc[list(show)]
fig, ax = plt.subplots(figsize=(10, 4.8))
for i, (name, r) in enumerate(q.iterrows()):
    color = PALETTE["teal"] if name == "segment rule" else PALETTE["grey"]
    ax.plot([r.low, r.high], [i, i], color=color, lw=2)
    ax.plot(r.per_1000, i, "o", ms=9, color=color)
    ax.text(58, i, f"{'−' if r.per_1000 < 0 else '+'}${abs(r.per_1000):.0f}", ha="right", va="center", color=PALETTE["ink"],
            fontweight="bold" if name == "segment rule" else "normal")
ax.axvline(0, color=PALETTE["ink"], lw=1.2)
ax.set_xlim(-80, 60)
ax.set_yticks(range(len(q)), list(show.values()))
ax.grid(axis="y", visible=False)
ax.set_xlabel("Revenue minus contact cost, $ per 1,000 customers (95% interval)")
headline(ax, "A two-group rule turns a losing campaign into a paying one", r"41,650 test customers; \$10 per sale, \$0.15 per contact")
savefig(fig, "decision", str(FIG))
plt.show()

# %% [markdown]
# Simple check by hand: in the test set the rule covers 38.7% of customers and their lift is 2.05 points. That is worth
# 0.387 x (0.0205 x \$10 - \$0.15) x 1,000 = about \$21.
#
# The rule clearly beats sending to everyone and sending to the same number of random customers. Against the models the
# difference is in its favour but mostly within noise.

# %% [markdown]
# ## 7. What would change the decision?
#
# \$10 is the selling price. The real gain is the profit on a sale, which the exercise does not give.

# %%
grid = np.linspace(4, 10, 61)
lift, size = metrics["test_inside_rule"], metrics["test_inside_rule"]["customers"] / len(test)
value = {k: size * (grid * lift[k] / 100 - promo.COST) * 1000 for k in ("lift_pp", "low_pp", "high_pp")}
be = metrics["break_even_profit_per_sale"]
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.fill_between(grid, value["low_pp"], value["high_pp"], color=PALETTE["teal"], alpha=0.15, lw=0)
ax.plot(grid, value["lift_pp"], color=PALETTE["teal"])
ax.axhline(0, color=PALETTE["ink"], lw=1.2)
ax.plot(be["estimate"], 0, "o", ms=9, color=PALETTE["ink"])
ax.annotate(f"breaks even at ${be['estimate']:.2f}", (be["estimate"], 0), xytext=(be["estimate"] - 0.1, 9), ha="right", color=PALETTE["ink"])
ax.set_xlabel("Profit per sale, $")
ax.set_ylabel("$ per 1,000 customers")
headline(ax, "The rule only pays if a sale earns more than about $7", "Test set, two-group rule; shaded band is the 95% interval")
savefig(fig, "profit", str(FIG))
plt.show()
tables["profit_sensitivity"].set_index("profit_per_sale")

# %% [markdown]
# ## 8. Next step and limits
#
# **Next step.** Get the real profit per sale. If it is above the break-even point, confirm the rule with a new test: customers in the
# two groups only, half contacted and half not. The last column above gives the customers needed per group. It assumes the true
# lift equals the one measured here, so treat it as a minimum.
#
# **Limits**
#
# - The fields are anonymous, so the result shows who responds and not why.
# - An earlier version of this study had already looked at the test set. The rule here was chosen on training rows only, but
#   only a new experiment gives a completely fresh check.
# - One product, one campaign, no dates. Repeat purchases, opt-outs and later effects are not in the data.
# - The intervals treat the rule as fixed and do not cover changes in customers over time.
