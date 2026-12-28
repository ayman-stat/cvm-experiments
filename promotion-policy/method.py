"""The steps around the model: break the problem down, test hypotheses, spend a budget, act, and read the result."""
from __future__ import annotations

import numpy as np
import pandas as pd
import promo
from promo import COST, PRICE
from scipy import stats


# ---------------------------------------------------------------- step 4: break the problem down
def levers(lift: float, profit: float = PRICE, cost: float = COST) -> pd.DataFrame:
    """Net value per contact = lift x profit - cost. How far must each lever move, alone, for the campaign to break even?"""
    rows = [("extra purchases per 100 contacts", 100 * lift, 100 * cost / profit),
            ("profit per sale, $", profit, cost / lift),
            ("cost per contact, $", cost, lift * profit)]
    out = pd.DataFrame(rows, columns=["lever", "now", "needed"])
    return out.assign(change_pct=100 * (out.needed / out.now - 1))


def diagnose(d: pd.DataFrame, pair) -> dict:
    """Do the groups differ in how much they buy anyway, or in how they react to the promotion?"""
    control = d[d.t == 0]
    counts = pd.crosstab([control[c] for c in pair], control.purchase)
    lifts = pd.DataFrame([promo.effect(g) for _, g in d.groupby(list(pair))])
    weight = 1 / lifts.se_pp**2
    pooled = (weight * lifts.lift_pp).sum() / weight.sum()
    q = (weight * (lifts.lift_pp - pooled) ** 2).sum()
    return dict(buy_anyway_p=float(stats.chi2_contingency(counts).pvalue), reaction_p=float(stats.chi2.sf(q, len(lifts) - 1)),
                buy_anyway_low=100 * float(lifts.rate_control.min()), buy_anyway_high=100 * float(lifts.rate_control.max()),
                lift_low=float(lifts.lift_pp.min()), lift_high=float(lifts.lift_pp.max()))


# ---------------------------------------------------------------- steps 5 and 6: hypotheses and verdicts
def holm(p) -> np.ndarray:
    """Holm-adjusted p-values for several tests read together."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def harmed_groups(d: pd.DataFrame, pair) -> pd.DataFrame:
    """One-sided test in every group that the promotion lowers purchases."""
    rows = [dict(zip(pair, map(int, key))) | promo.effect(g) for key, g in d.groupby(list(pair))]
    out = pd.DataFrame(rows)
    return out.assign(p_adjusted=holm(stats.norm.cdf(out.lift_pp / out.se_pp)))


def hypotheses(test: pd.DataFrame, mask, policies: pd.DataFrame, pair) -> pd.DataFrame:
    """Each belief, the result that would prove it wrong, and what the test set says."""
    everyone, inside, outside = promo.effect(test), promo.effect(test[mask]), promo.effect(test[~mask])
    gap = inside["lift_pp"] - outside["lift_pp"]
    half = 1.96 * np.hypot(inside["se_pp"], outside["se_pp"])
    rule = policies.set_index("rule")
    buyers, boost = rule.loc["most likely buyers, same size"], rule.loc["boosting, two models"]
    harm = harmed_groups(test, pair).p_adjusted.min()
    bar = 100 * promo.BREAK_EVEN

    def verdict(supported, rejected=False):
        return "supported" if supported else "rejected" if rejected else "not shown"

    def span(low, high, unit="points"):
        return f"{low:.2f} to {high:.2f} {unit}" if unit == "points" else f"${low:.0f} to ${high:.0f}".replace("$-", "−$")

    rows = [
        ("The promotion makes people buy", "The lift interval includes zero",
         f"Lift {span(everyone['low_pp'], everyone['high_pp'])}", verdict(everyone["low_pp"] > 0)),
        ("Sending to everyone pays", "The lift interval sits below 1.5 points",
         f"Lift {span(everyone['low_pp'], everyone['high_pp'])}", verdict(everyone["low_pp"] > bar, everyone["high_pp"] < bar)),
        ("Some groups react more than others", "No difference between the chosen groups and the rest",
         f"Difference {span(gap - half, gap + half)}", verdict(gap - half > 0)),
        ("The promotion puts some customers off", "No group shows a reliable drop",
         f"Smallest adjusted p = {harm:.2f}", verdict(harm < 0.05)),
        ("The likeliest buyers are the wrong people to target", "Targeting them does as well as the rule",
         f"Rule ahead by {span(buyers.gap_low, buyers.gap_high, '$')} per 1,000", verdict(buyers.gap_low > 0, buyers.gap_high < 0)),
        ("Machine learning picks better than a simple rule", "The model is not ahead of the rule",
         f"Rule ahead by {span(boost.gap_low, boost.gap_high, '$')} per 1,000", verdict(boost.gap_high < 0, boost.gap_low > 0)),
    ]
    return pd.DataFrame(rows, columns=["belief", "proved_wrong_if", "evidence", "verdict"])


# ---------------------------------------------------------------- step 7: spend a limited budget
def allocate(groups: pd.DataFrame, budget: int, profit: float = PRICE, cost: float = COST) -> np.ndarray:
    """Contacts per group that maximise sum(contacts x (lift x profit - cost)) with contacts <= group size and total <= budget.

    Every contact costs the same, so filling the best groups first is the exact optimum (checked against a solver in the tests).
    """
    gain = groups.lift.to_numpy() * profit - cost
    contacts, left = np.zeros(len(groups), int), int(budget)
    for i in np.argsort(-gain, kind="stable"):
        if gain[i] <= 0 or left == 0:
            break
        contacts[i] = min(int(groups.customers.iloc[i]), left)
        left -= contacts[i]
    return contacts


def budget_table(rule, train, test, gain, shares=(0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0)) -> pd.DataFrame:
    """Plan with training lifts, then value the plan on the test set. A partly funded group is sampled evenly."""
    pair = list(rule.pair_)
    size = test.groupby(pair).size()
    groups = pd.DataFrame({"lift": rule.lift_.reindex(size.index), "customers": size}).reset_index()
    index = pd.MultiIndex.from_frame(test[pair])
    rows = []
    for share in shares:
        contacts = allocate(groups, int(share * len(test)))
        funded = pd.Series(contacts / groups.customers.to_numpy(), index=pd.MultiIndex.from_frame(groups[pair]))
        weight = funded.reindex(index).to_numpy()
        rows.append(dict(budget_share=share, budget=int(share * len(test)), used=int(contacts.sum()), **promo.interval(weight * gain),
                         random_same_size=1000 * contacts.sum() / len(test) * gain.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- steps 8 and 9: act, then measure
def read_campaign(buyers_contacted: int, contacted: int, buyers_held: int, held: int, profit: float, cost: float = COST) -> dict:
    """Decide from a finished campaign with a random hold-out: scale, stop, or keep testing."""
    a, b = buyers_contacted / contacted, buyers_held / held
    half = 1.96 * np.sqrt(a * (1 - a) / contacted + b * (1 - b) / held)
    lift, hurdle = a - b, cost / profit
    verdict = "scale" if lift - half > hurdle else "stop" if lift + half < hurdle else "keep testing"
    return dict(verdict=verdict, lift_pp=100 * lift, low_pp=100 * (lift - half), high_pp=100 * (lift + half), hurdle_pp=100 * hurdle)


def rehearse(per_group: int, control: float, lifts, profit: float = PRICE, runs: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Run the planned test on simulated customers whose true lift is known. How often is the verdict right?"""
    rng = np.random.default_rng(seed)
    rows = []
    for lift in lifts:
        a, b = rng.binomial(per_group, control + lift, runs), rng.binomial(per_group, control, runs)
        share = pd.Series([read_campaign(x, per_group, y, per_group, profit)["verdict"] for x, y in zip(a, b)]).value_counts(normalize=True)
        rows.append(dict(true_lift_pp=100 * lift, **{v.replace(" ", "_"): float(share.get(v, 0)) for v in ("scale", "keep testing", "stop")}))
    return pd.DataFrame(rows)
