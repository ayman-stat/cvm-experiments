"""Turn the study into a contact list.

python act.py customers.csv contacts.csv --profit 10 --budget 5000 --holdout 0.5

customers.csv needs ID, V4 and V5. The output says who to contact and who to leave alone on purpose, so the
campaign can be measured afterwards.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from method import allocate
from promo import COST

RULE = Path(__file__).resolve().parent / "results" / "rule.json"


def plan(customers: pd.DataFrame, profit: float, budget: int | None = None, holdout: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Add `action`: contact, hold out (eligible, left alone at random) or skip."""
    spec = json.loads(RULE.read_text(encoding="utf-8"))
    fields = spec["fields"]
    missing = {"ID", *fields} - set(customers.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if customers.ID.duplicated().any():
        raise ValueError("Duplicate customer IDs")
    if not 0 < holdout < 1 or profit <= 0:
        raise ValueError("Need 0 < holdout < 1 and a positive profit")
    known = pd.DataFrame(spec["groups"])
    out = customers.reset_index(drop=True)
    sizes = out.groupby(fields).size().rename("customers").reset_index().merge(known, on=fields)
    # the budget counts contacts, so allow for the customers held out on purpose
    eligible = len(out) if budget is None else int(budget / (1 - holdout))
    take = allocate(sizes, eligible, profit)
    rng = np.random.default_rng(seed)
    action = np.full(len(out), "skip", dtype=object)
    for row, n in zip(sizes.itertuples(index=False), take):
        members = np.flatnonzero(np.logical_and.reduce([out[f] == getattr(row, f) for f in fields]))
        chosen = rng.permutation(members)[:n]
        cut = int(len(chosen) * (1 - holdout))
        action[chosen[:cut]], action[chosen[cut:]] = "contact", "hold out"
    return out.assign(action=action)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("customers")
    p.add_argument("contacts")
    p.add_argument("--profit", type=float, required=True, help="profit per sale in dollars, not the price")
    p.add_argument("--budget", type=int, help="most customers you can contact")
    p.add_argument("--holdout", type=float, default=0.5, help="share of eligible customers left alone to measure the effect")
    a = p.parse_args()
    out = plan(pd.read_csv(a.customers), a.profit, a.budget, a.holdout)
    out[["ID", "action"]].to_csv(a.contacts, index=False)
    n = out.action.value_counts()
    print(f"contact {n.get('contact', 0):,}, hold out {n.get('hold out', 0):,}, skip {n.get('skip', 0):,}, "
          f"contact cost ${COST * n.get('contact', 0):,.2f}")
    if not n.get("contact", 0):
        print(f"Nobody: at ${a.profit:.2f} profit per sale no group covers the contact cost.")


if __name__ == "__main__":
    main()
