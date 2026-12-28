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
# customers) earned **\$21 per 1,000 customers on data not used to choose it (95% interval \$6 to \$37)**. Machine learning
# models did not beat it. The result depends on profit: below about \$7.33 of profit per sale the rule stops paying.
#
# This notebook takes one problem through a full method, from the decision to the lessons:
#
# | Step | Question | Type of analysis |
# |---|---|---|
# | 1. Decision | What will change because of this work? | |
# | 2. Problem | What exactly counts as success? | |
# | 3. Facts | What happened, and can we trust the data? | Descriptive, experiment checks |
# | 4. Breakdown | Which parts make up the result? | Diagnostic |
# | 5. Hypotheses | What do we believe, and what would prove us wrong? | |
# | 6. Tests | Which beliefs survive? | Causal, diagnostic |
# | 7. Options | Which way of choosing customers is best? | Predictive, uplift, optimisation |
# | 8. Decision and action | What do we do on Monday? | Decision under cost |
# | 9. Measurement | How will we know it worked? | A/B test design |
# | 10. Review | What did we get wrong on the way? | |

# %%
import sys
import warnings
from pathlib import Path

HERE = next(p for p in [Path.cwd(), Path.cwd() / "promotion-policy"] if (p / "promo.py").exists())
sys.path[:0] = [str(HERE), str(HERE.parent / "ds")]
warnings.simplefilter("ignore")
import act
import matplotlib.pyplot as plt
import method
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
# ## Step 1. The decision
#
# Someone has to choose: send the promotion to everyone, to some customers, or to nobody. The analysis is useful only if it
# can change that choice. Doing nothing earns \$0, so that is the bar every option has to clear.

# %% [markdown]
# ## Step 2. The problem, stated precisely
#
# - **Outcome:** did the customer buy the product during the test?
# - **Measure of success:** revenue minus contact cost, per 1,000 customers. The purchase rate alone is not enough, because a campaign
#   can raise it and still lose money.
# - **Bar:** a contact costs \$0.15 and a sale brings \$10, so a contact must add at least 1.5 purchases per 100 customers.
# - **What does not count:** purchases by customers who would have bought anyway.

# %% [markdown]
# ## Step 3. The facts
#
# ### The data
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
# ### Was the experiment fair?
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
# ### What happened?

# %%
avg = pd.DataFrame({"training": promo.effect(train), "test": promo.effect(test)}).T
avg[["rate_control", "rate_treated"]] *= 100
print(f"lift needed to pay for a contact: {100 * promo.BREAK_EVEN:.2f} points")
avg[["rate_control", "rate_treated", "lift_pp", "low_pp", "high_pp"]]

# %% [markdown]
# The promotion works: purchases more than double. It still loses money when sent to everyone, because the whole
# interval sits below 1.5 points. So the useful question is not "does it work?" but "for whom does it work well enough?".

# %% [markdown]
# ## Step 4. Break the problem down
#
# Value per contact = extra purchases x profit per sale - cost. That gives three levers. How far would each one have to move,
# alone, before sending to everyone breaks even?

# %%
method.levers(promo.effect(train)["lift_pp"] / 100).set_index("lever")

# %% [markdown]
# The average lift would have to rise by 59%, or the cost fall by 37%. Neither is a targeting decision. But the average hides
# something: it mixes customers who respond with customers who don't. So the fourth lever is **who** gets the message.

# %% [markdown]
# ## Step 5. Hypotheses
#
# Each belief comes with the result that would prove it wrong. They organise the analysis; they were not registered before the
# data was seen, so read the verdicts as evidence and not as a confirmation.

# %%
metrics, tables = study.run()  # chooses the rule on training rows, then reads the test set once
pd.set_option("display.max_colwidth", None)
tables["hypotheses"][["belief", "proved_wrong_if"]]

# %% [markdown]
# ## Step 6. Test them
#
# ### Who responds? (training data only)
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
# ### Do these groups buy more anyway, or do they react more?
#
# This is the diagnostic question. If the groups differed in how much they buy without a promotion, a normal purchase model
# could find them.

# %%
pd.DataFrame(metrics["diagnosis"]).T[["buy_anyway_low", "buy_anyway_high", "buy_anyway_p", "lift_low", "lift_high", "reaction_p"]]

# %% [markdown]
# Without the promotion the eight groups buy at similar rates (0.6% to 1.0% in training, and the differences are within noise).
# They differ in how they **react**. So a model of who buys without a promotion has almost nothing to learn:

# %%
print({k: round(v, 3) for k, v in metrics["purchase_models"].items()})

# %% [markdown]
# An AUC of 0.51 without the promotion is a coin flip. An uplift model that subtracts this noisy prediction adds noise to its ranking.
#
# ### The verdicts (test set)

# %%
tables["hypotheses"][["belief", "evidence", "verdict"]]

# %% [markdown]
# Two beliefs are supported, one is rejected, and three are not shown. "Not shown" is not "false": the data cannot settle them.
#
# The fifth line needs care. In general, people likely to buy are not the people a promotion changes. Here the two lists
# overlap, because almost everyone has the same low purchase rate without the promotion. So ranking by purchases *with* the
# promotion is nearly the same as ranking by reaction.

# %% [markdown]
# ## Step 7. Compare the options
#
# ### Choose on training data
#
# Two model families predict each customer's extra purchase rate, and every rule contacts a customer when the predicted gain
# covers the cost. Each rule is fitted on four fifths of the training data and valued on the rest, four times over.
# The decision was fixed in code: **take the simplest rule that is not clearly worse than the best one.**

# %%
print("chosen:", metrics["choice"])
tables["cross_validation"].set_index("rule")

# %% [markdown]
# The segment rule ties with the logistic model and beats boosting. The same two groups were found in most folds, so the rule
# is stable. It also fits in one sentence, needs no scoring service, and anyone can check it.

# %% [markdown]
# ### Read the test set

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
# ### What if the budget is small?
#
# With limited contacts the question becomes an optimisation: maximise total gain, with no more contacts than the budget and no
# more than each group holds. Every contact costs the same, so filling the best group first is the exact answer (the tests
# check it against a solver). The plan uses training lifts, and the test set values it.

# %%
b = tables["budget"]
fig, ax = plt.subplots(figsize=(10, 4.2))
x = 100 * b.budget_share
ax.fill_between(x, b.low, b.high, color=PALETTE["teal"], alpha=0.15, lw=0)
ax.plot(x, b.per_1000, "-o", ms=7, color=PALETTE["teal"])
ax.plot([0, 100], [0, 1000 * metrics["average_effect"]["test"]["lift_pp"] / 100 * promo.PRICE - 1000 * promo.COST], color=PALETTE["grey"])
ax.axhline(0, color=PALETTE["ink"], lw=1.2)
ax.text(99, 24, "best groups first", color=PALETTE["ink"], ha="right")
ax.text(62, -44, "random customers", color=PALETTE["ink"], ha="right")
ax.set_xlabel("Contacts allowed, % of all customers")
ax.set_ylabel("$ per 1,000 customers")
headline(ax, "Budget beyond 39% of customers should stay unspent", "Test set; shaded band is the 95% interval")
savefig(fig, "budget", str(FIG))
plt.show()
b.set_index("budget_share")

# %% [markdown]
# ## Step 8. Decide and act
#
# **Decision:** contact the two groups only, if a sale earns enough profit.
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
# **Action.** `act.py` turns the rule into a contact list. It takes the real profit per sale and the budget, and it leaves some
# eligible customers alone on purpose so the campaign can be measured. If no group covers its cost, it contacts nobody.

# %%
pd.DataFrame({f"profit {profit}, budget {budget or 'open'}": act.plan(test, profit, budget).action.value_counts()
              for profit, budget in ((10, None), (10, 5000), (7, None))}).fillna(0).astype(int)

# %% [markdown]
# ## Step 9. Measure the result
#
# After the campaign, compare contacted customers with the ones left alone. The reading rule is fixed now: **scale** if the whole
# interval is above the break-even lift, **stop** if it is all below, otherwise **keep testing**.
#
# There is no new campaign to read, so this is a rehearsal on simulated customers, with the planned 8,879 per group at \$10 per sale.
# It shows how often each verdict comes out when we know the true lift.

# %%
tables["rehearsal"].set_index("true_lift_pp")

# %% [markdown]
# At the lift measured here (2.05 points) the test says "scale" about 81% of the time. At the break-even lift it almost never
# says "scale" by mistake. If the true lift is 1 point it stops the campaign 85% of the time.
#
# **Side effects to watch in that test.** A promotion can also bring sales forward, teach customers to wait for discounts, or
# make them opt out of messages. This data records none of these, so the next test should track later purchases, opt-outs and margin.

# %% [markdown]
# ## Step 10. Review the mistakes
#
# | Mistake in an earlier version | How it was found | What changed |
# |---|---|---|
# | Compared only machine learning models and concluded nothing clearly beat doing nothing | Adding a simple rule | Always include a simple option |
# | Sample size gave about 71% power, not 80% | Simulating the test | Every formula gets a simulation test |
# | Treated the \$10 price as the gain | Asking what a sale really earns | The break-even profit is in the headline |
# | Looked at the test set before the method was final | Reading the history of the work | Rule chosen on training rows only, and a new test is still required |
#
# **Limits that remain**
#
# - The fields are anonymous, so the result shows who responds and not why.
# - One product, one campaign, no dates.
# - The intervals treat the rule as fixed and do not cover changes in customers over time.
