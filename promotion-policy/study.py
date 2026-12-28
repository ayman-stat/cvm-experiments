"""Run the study: python study.py. Writes results/metrics.json, CSV tables and figures."""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

from pathlib import Path

import method
import numpy as np
import pandas as pd
import promo
from joblib import Parallel, delayed
from promo import BREAK_EVEN, CANDIDATES, COST, PRICE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

OUT = Path(__file__).resolve().parent / "results"
REPEATS, FOLDS = 4, 5


def _fold(train, fit, held):
    """Fit every candidate on `fit` and score `held`. The value uses only customers the rule never saw."""
    a, b = train.iloc[fit], train.iloc[held]
    models = {k: make().fit(a) for k, make in CANDIDATES.items()}
    p0, p1 = models["boosting, two models"].purchase(b)
    gain = PRICE * promo.gain_score(b.t, b.purchase, p0, p1) - COST
    scores = {k: m.predict(b) for k, m in models.items()}
    return held, {k: (s > BREAK_EVEN) * gain for k, s in scores.items()}, gain, models["segment rule"]


def cross_validate(train, repeats=REPEATS, folds=FOLDS, jobs=6):
    """Value of each rule for customers it was not fitted on, averaged over repeated splits."""
    strata = 2 * train.t + train.purchase
    work = [s for r in range(repeats) for s in StratifiedKFold(folds, shuffle=True, random_state=r).split(train, strata)]
    values = {k: np.zeros(len(train)) for k in CANDIDATES}
    everyone, picks = np.zeros(len(train)), []
    for held, v, gain, rule in Parallel(jobs)(delayed(_fold)(train, *s) for s in work):
        for k in values:
            values[k][held] += v[k] / repeats
        everyone[held] += gain / repeats
        picks.append((rule.pair_, tuple(rule.cells_)))
    return values, everyone, picks


def evaluate(train, test, chosen):
    """Fit on all training rows and read the test set for the chosen rule and its references."""
    fitted = {k: make().fit(train) for k, make in CANDIDATES.items()}
    p0, p1 = fitted["boosting, two models"].purchase(test)
    gain = PRICE * promo.gain_score(test.t, test.purchase, p0, p1) - COST
    masks = {"send to everyone": np.ones(len(test), bool)}
    masks |= {k: m.predict(test) > BREAK_EVEN for k, m in fitted.items()}
    size = int(masks[chosen].sum())
    masks["most likely buyers, same size"] = promo.top(p1, size)
    masks["first version: boosting uplift, top 25%"] = promo.top(p1 - p0, len(test) // 4)
    masks["first version: most likely buyers, top 25%"] = promo.top(p1, len(test) // 4)
    values = {k: m * gain for k, m in masks.items()}
    values["random customers, same size"] = gain * size / len(test)
    rows = []
    for k, v in values.items():
        gap = promo.interval(values[chosen] - v)
        rows.append(dict(rule=k, contacts=int(masks[k].sum()) if k in masks else size, **promo.interval(v),
                         chosen_minus_this=gap["per_1000"], gap_low=gap["low"], gap_high=gap["high"]))
    auc = {f"auc_{n}": float(roc_auc_score(test.purchase[test.t == arm], p[test.t == arm]))
           for arm, n, p in ((0, "without_promotion", p0), (1, "with_promotion", p1))}
    return pd.DataFrame(rows), masks[chosen], fitted, auc, gain


def run():
    OUT.mkdir(exist_ok=True)
    train, test = promo.load("training.csv"), promo.load("Test.csv")
    if set(train.ID) & set(test.ID):
        raise ValueError("Training and test share customers")
    smd, joint = promo.balance(train)
    _, joint_test = promo.balance(test)

    # 1. choose on training rows only
    values, everyone, picks = cross_validate(train)
    chosen, gaps = promo.choose(values)
    cv = pd.DataFrame([dict(rule="send to everyone", **promo.interval(everyone))]
                      + [dict(rule=k, **promo.interval(v), best_minus_this=gaps[k]["per_1000"], gap_low=gaps[k]["low"],
                              gap_high=gaps[k]["high"]) for k, v in values.items()])

    # 2. read the test set
    policies, mask, fitted, auc, gain = evaluate(train, test, chosen)
    rule = fitted["segment rule"]
    inside, outside = promo.effect(test[mask]), promo.effect(test[~mask])

    # 3. what would change the decision, and the next test
    margins = []
    for value in (5, 6, 7, 8, 9, 10):
        v = mask * (value * promo.gain_score(test.t, test.purchase, *fitted["boosting, two models"].purchase(test)) - COST)
        lift, control = inside["lift_pp"] / 100, inside["rate_control"]
        need = promo.sample_size(control, lift, COST / value) if lift > COST / value else None
        margins.append(dict(profit_per_sale=value, break_even_pp=100 * COST / value, **promo.interval(v), test_per_group=need))

    cells = [dict(zip(rule.pair_, key)) | dict(contact=tuple(map(int, key)) in rule.cells_) | promo.effect(g)
             for key, g in train.groupby(list(rule.pair_))]
    tables = {"cross_validation": cv, "policies": policies, "segments_train": pd.DataFrame(cells),
              "profit_sensitivity": pd.DataFrame(margins),
              "levers": method.levers(promo.effect(train)["lift_pp"] / 100),
              "hypotheses": method.hypotheses(test, mask, policies, rule.pair_),
              "budget": method.budget_table(rule, train, test, gain),
              "rehearsal": method.rehearse(margins[-1]["test_per_group"], inside["rate_control"],
                                           (0.010, BREAK_EVEN, inside["lift_pp"] / 100, 0.025))}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")
    metrics = {
        "data": {"train": len(train), "test": len(test), "srm_p_train": promo.srm_pvalue(train.t), "srm_p_test": promo.srm_pvalue(test.t),
                 "balance_joint_p_train": joint, "balance_joint_p_test": joint_test, "max_abs_smd_train": float(smd.abs().max())},
        "average_effect": {"train": promo.effect(train), "test": promo.effect(test)},
        "choice": {"rule": chosen, "fields": list(rule.pair_), "cells": rule.cells_,
                   "folds_with_same_rule": sum(p == (rule.pair_, tuple(rule.cells_)) for p in picks), "folds": len(picks)},
        "test_inside_rule": inside, "test_outside_rule": outside,
        "break_even_profit_per_sale": {"estimate": 100 * COST / inside["lift_pp"], "low": 100 * COST / inside["high_pp"],
                                       "high": 100 * COST / inside["low_pp"]},
        "purchase_models": auc,
    }
    metrics["diagnosis"] = {"train": method.diagnose(train, rule.pair_), "test": method.diagnose(test, rule.pair_)}
    groups = [dict(zip(rule.pair_, map(int, k))) | {"lift": float(v)} for k, v in rule.lift_.items()]
    (OUT / "rule.json").write_text(json.dumps({"fields": list(rule.pair_), "groups": groups}, indent=2) + "\n", encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
    return metrics, tables


if __name__ == "__main__":
    m, t = run()
    print(json.dumps(m["choice"]))
    for name in t:
        print(f"\n{name}\n{t[name].round(2).to_string(index=False)}")
