"""Promotion study: statistics checked by simulation on synthetic customers, and published numbers checked against results."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "promotion-policy"
sys.path.insert(0, str(ROOT))
import promo  # noqa: E402
import study  # noqa: E402


def customers(n, seed=0, lift=0.05, base=0.02):
    """Randomised customers where only V4 = 2 with V5 in {1, 3} respond to the promotion."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"ID": np.arange(n), "V1": r.integers(0, 4, n), "V2": r.normal(30, 5, n), "V3": r.normal(0, 1, n),
                      "V4": r.integers(1, 3, n), "V5": r.integers(1, 5, n), "V6": r.integers(1, 5, n), "V7": r.integers(1, 3, n)})
    d["t"] = r.integers(0, 2, n)
    responds = (d.V4 == 2) & d.V5.isin([1, 3])
    d["purchase"] = (r.random(n) < base + lift * d.t * responds).astype(int)
    d["Promotion"] = np.where(d.t == 1, "Yes", "No")
    return d


def test_data_contract_rejects_bad_files():
    good = customers(200).drop(columns="t")
    assert promo.validate(good, 200).t.isin([0, 1]).all()
    for bad in (good.assign(ID=1), good.assign(V2=np.nan), good.assign(Promotion="Yes"), good.assign(purchase=2)):
        with pytest.raises(ValueError, match="Data contract failed"):
            promo.validate(bad, 200)


def test_fairness_checks_pass_a_random_split_and_catch_a_broken_one():
    d = customers(20000)
    assert promo.srm_pvalue(d.t) > 0.01 and promo.balance(d)[1] > 0.01
    broken = d[~((d.t == 1) & (d.V4 == 1) & (d.ID % 5 == 0))]
    assert promo.srm_pvalue(broken.t) < 0.001 and promo.balance(broken)[1] < 0.001


def test_effect_matches_a_hand_calculation():
    e = promo.effect(pd.DataFrame({"t": [1, 1, 1, 0, 0], "purchase": [1, 1, 0, 1, 0]}))
    assert e["lift_pp"] == pytest.approx(100 / 6)


def test_gain_score_is_unbiased_with_poor_predictions_and_covers():
    estimates, covered = [], 0
    for seed in range(300):
        d = customers(4000, seed, lift=0.08)
        i = promo.interval(promo.gain_score(d.t, d.purchase, np.full(len(d), 0.3), np.full(len(d), 0.1)))
        estimates.append(i["per_1000"])
        covered += i["low"] <= 20 <= i["high"]  # a quarter of customers respond by 8 points, so 20 per 1,000
    assert np.mean(estimates) == pytest.approx(20, abs=1.5)
    assert covered / 300 > 0.91


def test_segment_rule_finds_the_responding_groups():
    rule = promo.SegmentRule().fit(customers(40000))
    assert rule.pair_ == ("V4", "V5") and rule.cells_ == [(2, 1), (2, 3)]
    fresh = customers(1000, 9)
    np.testing.assert_array_equal(rule.predict(fresh) > promo.BREAK_EVEN, (fresh.V4 == 2) & fresh.V5.isin([1, 3]))


def test_segment_rule_ignores_groups_it_never_saw():
    d = customers(20000)
    rule = promo.SegmentRule().fit(d[d.V5 != 4])
    assert not (rule.predict(d[d.V5 == 4]) > promo.BREAK_EVEN).any()


def test_choose_prefers_the_simple_rule_only_when_it_ties():
    noise = np.random.default_rng(0).normal(0, 1, 5000)
    assert promo.choose({"simple": noise, "complex": noise[::-1] + 0.001})[0] == "simple"
    assert promo.choose({"simple": noise, "complex": noise + 1})[0] == "complex"


def test_cross_validation_never_values_a_customer_the_rule_was_fitted_on(monkeypatch):
    seen = []

    def spy(train, fit, held):
        seen.append(len(set(fit) & set(held)))
        return original(train, fit, held)

    original = study._fold
    monkeypatch.setattr(study, "_fold", spy)
    monkeypatch.setattr(promo, "GBM", promo.GBM | {"max_iter": 5})
    values, everyone, picks = study.cross_validate(customers(12000), repeats=1, folds=3, jobs=1)
    assert seen == [0, 0, 0] and len(picks) == 3
    assert values["segment rule"].mean() > everyone.mean()


def test_sample_size_gives_the_promised_power():
    control, lift, hurdle = 0.008, 0.025, 0.012
    n, r = promo.sample_size(control, lift, hurdle), np.random.default_rng(1)
    a, b = r.binomial(n, control + lift, 20000) / n, r.binomial(n, control, 20000) / n
    low = a - b - 1.96 * np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    assert np.mean(low > hurdle) == pytest.approx(0.80, abs=0.03)
    with pytest.raises(ValueError):
        promo.sample_size(control, 0.01, 0.012)


def test_published_numbers_match_the_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    m = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(ROOT / "results" / "policies.csv").set_index("rule")
    assert m["choice"]["rule"] == "segment rule" and m["choice"]["cells"] == [[2, 1], [2, 3]]
    money = lambda v: f"{'−' if v < 0 else ''}${abs(v):.0f}"  # noqa: E731
    published = dict(re.findall(r"^\| (?:\*\*)?([^|*]+?)(?:\*\*)? \| [\d,]+ \| (.+?) \|$", text, re.M))
    labels = {"Send to everyone": "send to everyone", "Two groups (the rule)": "segment rule",
              "Same number of random customers": "random customers, same size",
              "Same number of most likely buyers": "most likely buyers, same size",
              "Logistic uplift model": "logistic, two models", "Boosting uplift model": "boosting, two models"}
    assert set(labels) <= set(published)
    for label, key in labels.items():
        r = rows.loc[key]
        assert published[label].replace("**", "") == f"{money(r.per_1000)} ({money(r.low)} to {money(r.high)})", label
    be = m["break_even_profit_per_sale"]
    needed = pd.read_csv(ROOT / "results" / "profit_sensitivity.csv").set_index("profit_per_sale").test_per_group
    assert f"{needed[10]:,.0f} customers per group" in text and f"at $9 it needs {needed[9]:,.0f}" in text
    assert f"${be['estimate']:.2f} of profit per sale (95% interval ${be['low']:.2f} to ${be['high']:.2f})" in text
    assert f"{m['test_inside_rule']['lift_pp']:.2f} points" in text
