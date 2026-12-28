"""Promotion study: the steps around the model, checked against solvers, simulation and hand calculations."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1] / "promotion-policy"
sys.path.insert(0, str(ROOT))
import act  # noqa: E402
import method  # noqa: E402


def groups_of_customers(n=8000, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"ID": np.arange(n), "V4": r.integers(1, 3, n), "V5": r.integers(1, 5, n)})


def test_each_lever_alone_reaches_break_even():
    t = method.levers(0.01, profit=10, cost=0.15).set_index("lever").needed
    assert t.iloc[0] / 100 * 10 == pytest.approx(0.15) and 0.01 * t.iloc[1] == pytest.approx(0.15)
    assert 0.01 * 10 == pytest.approx(t.iloc[2])


@pytest.mark.parametrize("budget", [0, 700, 2500, 10**6])
def test_allocation_matches_a_linear_programming_solver(budget):
    r = np.random.default_rng(budget)
    for _ in range(20):
        g = pd.DataFrame({"lift": r.uniform(-0.01, 0.04, 6), "customers": r.integers(50, 900, 6)})
        gain = g.lift * 10 - 0.15
        best = linprog(-gain, A_ub=[np.ones(6)], b_ub=[budget], bounds=[(0, c) for c in g.customers])
        contacts = method.allocate(g, budget)
        assert contacts.sum() <= budget and (contacts <= g.customers).all()
        assert contacts @ gain == pytest.approx(-best.fun, abs=1e-6)


def test_holm_matches_a_hand_calculation():
    np.testing.assert_allclose(method.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_diagnosis_separates_buying_anyway_from_reacting():
    r, n = np.random.default_rng(1), 60000
    d = groups_of_customers(n).assign(t=r.integers(0, 2, n))
    reacts = d.assign(purchase=(r.random(n) < 0.03 + 0.05 * d.t * (d.V4 == 2)).astype(int))
    buys = d.assign(purchase=(r.random(n) < 0.03 + 0.05 * (d.V4 == 2)).astype(int))
    a, b = method.diagnose(reacts, ("V4", "V5")), method.diagnose(buys, ("V4", "V5"))
    assert a["reaction_p"] < 1e-6 < 0.01 < a["buy_anyway_p"]
    assert b["buy_anyway_p"] < 1e-6 < 0.01 < b["reaction_p"]


def test_campaign_reading_covers_the_three_verdicts():
    read = lambda bought: method.read_campaign(bought, 10000, 80, 10000, profit=10)["verdict"]  # noqa: E731
    assert [read(400), read(230), read(90)] == ["scale", "keep testing", "stop"]


def test_rehearsal_rarely_scales_a_campaign_that_only_breaks_even():
    t = method.rehearse(8879, 0.007, (0.0, 0.015, 0.04), runs=2000).set_index("true_lift_pp")
    assert t.scale.loc[1.5] < 0.04 and t.stop.loc[0.0] > 0.99 and t.scale.loc[4.0] > 0.99


def test_contact_list_respects_the_rule_the_budget_and_the_holdout():
    d = groups_of_customers()
    out = act.plan(d, profit=10, budget=500, holdout=0.2)
    n = out.action.value_counts()
    assert 498 <= n["contact"] <= 500 and n["hold out"] == pytest.approx(125, abs=3) and len(out) == len(d)
    touched = out[out.action != "skip"]
    assert (touched.V4 == 2).all() and touched.V5.isin([1, 3]).all()
    full = act.plan(d, profit=10)
    assert set(full[full.action != "skip"].ID) == set(d[(d.V4 == 2) & d.V5.isin([1, 3])].ID)


def test_contact_list_stays_empty_when_profit_is_too_low_or_groups_are_unknown():
    d = groups_of_customers()
    assert (act.plan(d, profit=5).action == "skip").all()
    assert (act.plan(d.assign(V5=99), profit=10).action == "skip").all()


def test_contact_list_rejects_bad_input():
    d = groups_of_customers(50)
    for bad, kwargs in ((d.drop(columns="V4"), {}), (d.assign(ID=1), {}), (d, {"holdout": 0}), (d, {"profit": -1})):
        with pytest.raises(ValueError):
            act.plan(bad, **{"profit": 10} | kwargs)


def test_contact_list_command_runs(tmp_path):
    groups_of_customers(400).to_csv(tmp_path / "in.csv", index=False)
    run = subprocess.run([sys.executable, str(ROOT / "act.py"), str(tmp_path / "in.csv"), str(tmp_path / "out.csv"), "--profit", "10"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert set(pd.read_csv(tmp_path / "out.csv").action) == {"contact", "hold out", "skip"}


def test_published_method_numbers_match_the_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    with open(ROOT / "results" / "hypotheses.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert f"| {r['belief']} | {r['evidence']} | {r['verdict'].capitalize()} |" in readme
    counts = pd.Series([r["verdict"] for r in rows]).value_counts()
    assert (counts["supported"], counts["rejected"], counts["not shown"]) == (2, 1, 3)
    levers = pd.read_csv(ROOT / "results" / "levers.csv").change_pct
    assert f"lift would need to rise {levers[0]:.0f}% or the cost fall {-levers[2]:.0f}%" in readme
    rehearsal = pd.read_csv(ROOT / "results" / "rehearsal.csv").scale
    assert f'says "scale" {100 * rehearsal[2]:.0f}% of the time' in readme and f"about {100 * rehearsal[1]:.0f}% of the time" in readme
