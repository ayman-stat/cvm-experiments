"""Building blocks for the promotion study: data checks, treatment effects, targeting rules and policy values.

Everything that touches the outcome is fitted on training rows and applied to other rows. `study.py` runs the analysis.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

DATA = Path(__file__).resolve().parent / "data"
URL = "https://raw.githubusercontent.com/udacity/DSND_Term2/master/portfolio_exercises/Experiments/data/"
FILES = {
    "training.csv": ("4d48190fd0d6a65d3874fa9a9ac79d89007579716366c2cfe140ae999088aa4f", 84534),
    "Test.csv": ("f5607ca0b2f6a6580ee2085659387b45735e81b41cad97c756ba068fcc06a625", 41650),
}
CATEGORICAL = ["V1", "V4", "V5", "V6", "V7"]
NUMERIC = ["V2", "V3"]
FEATURES = [f"V{i}" for i in range(1, 8)]
PRICE, COST = 10.0, 0.15  # dollars per sale (selling price, not margin) and per contact, both from the exercise
BREAK_EVEN = COST / PRICE  # extra purchases per contact needed to pay for the contact
GBM = dict(max_iter=90, learning_rate=0.06, max_leaf_nodes=7, min_samples_leaf=250, l2_regularization=3,
           early_stopping=False, random_state=42)


# ---------------------------------------------------------------- data
def load(name: str) -> pd.DataFrame:
    """Read one official file (downloaded once), check its hash and its contents, and add `t` (1 = got the promotion)."""
    digest, rows = FILES[name]
    path = DATA / name
    raw = path.read_bytes() if path.exists() else urlopen(URL + name, timeout=90).read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"{name}: the file differs from the version this study used")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return validate(pd.read_csv(path), rows)


def validate(d: pd.DataFrame, rows: int) -> pd.DataFrame:
    problems = []
    if len(d) != rows or d.ID.nunique() != rows:
        problems.append("row count or duplicate IDs")
    if d.isna().any().any() or not np.isfinite(d[FEATURES]).all().all():
        problems.append("missing or infinite values")
    if set(d.Promotion) != {"Yes", "No"} or set(d.purchase) != {0, 1}:
        problems.append("unexpected Promotion or purchase values")
    if problems:
        raise ValueError("Data contract failed: " + "; ".join(problems))
    return d.assign(t=d.Promotion.eq("Yes").astype(int))


# ---------------------------------------------------------------- was the experiment fair?
def srm_pvalue(t) -> float:
    """Sample ratio mismatch: does the split fit the planned 50/50?"""
    treated = int(np.sum(t))
    return float(stats.chisquare([treated, len(t) - treated]).pvalue)


def balance(d: pd.DataFrame) -> tuple[pd.Series, float]:
    """Standardised mean differences, and one joint test that all features have equal means in both groups."""
    m = pd.get_dummies(d[FEATURES], columns=CATEGORICAL, drop_first=True).astype(float)
    a, b = m[d.t == 1], m[d.t == 0]
    diff = a.mean() - b.mean()
    cov = a.cov() / len(a) + b.cov() / len(b)
    joint = float(stats.chi2.sf(diff @ np.linalg.solve(cov, diff), len(diff)))
    x, y = d.loc[d.t == 1, FEATURES], d.loc[d.t == 0, FEATURES]
    return (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2), joint


# ---------------------------------------------------------------- effects
def effect(d: pd.DataFrame) -> dict:
    """Difference in purchase rate between the randomised groups, with a 95% interval, in percentage points."""
    a, b = d.loc[d.t == 1, "purchase"], d.loc[d.t == 0, "purchase"]
    lift = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    return dict(customers=len(d), treated=len(a), control=len(b), buyers_treated=int(a.sum()), buyers_control=int(b.sum()),
                rate_treated=a.mean(), rate_control=b.mean(), lift_pp=100 * lift, low_pp=100 * (lift - 1.96 * se),
                high_pp=100 * (lift + 1.96 * se), se_pp=100 * se)


def gain_score(t, y, p0, p1) -> np.ndarray:
    """Per-customer score whose average is the effect of the promotion (doubly robust, known 50/50 assignment).

    p0 and p1 only reduce noise. Because assignment was random, the average stays unbiased even if they are poor,
    provided they were fitted on other customers.
    """
    t, y = np.asarray(t), np.asarray(y)
    return p1 - p0 + 2 * t * (y - p1) - 2 * (1 - t) * (y - p0)


def interval(values) -> dict:
    """Mean per 1,000 customers with a 95% interval."""
    v = np.asarray(values, float)
    mean, half = 1000 * v.mean(), 1960 * v.std(ddof=1) / np.sqrt(len(v))
    return dict(per_1000=mean, low=mean - half, high=mean + half)


# ---------------------------------------------------------------- targeting rules
class SegmentRule:
    """Contact the cells of one pair of categorical fields whose training lift pays for the contact.

    The pair is chosen by inner cross-validation on the training rows only, so the search itself is part of the fit.
    """

    def __init__(self, folds: int = 5, seed: int = 0):
        self.folds, self.seed = folds, seed

    @staticmethod
    def _lift(d, pair):
        rates = d.groupby([*pair, "t"]).purchase.mean().unstack("t")
        return rates[1] - rates[0]

    @staticmethod
    def _lookup(lift, d, pair):
        return lift.reindex(pd.MultiIndex.from_frame(d[list(pair)])).fillna(0).to_numpy()

    def fit(self, d):
        t, y = d.t.to_numpy(), d.purchase.to_numpy()
        z = 2 * y * (2 * t - 1)
        splits = list(StratifiedKFold(self.folds, shuffle=True, random_state=self.seed).split(d, 2 * t + y))
        self.scores_ = {}
        for pair in combinations(CATEGORICAL, 2):
            value = np.zeros(len(d))
            for fit, held in splits:
                send = self._lookup(self._lift(d.iloc[fit], pair), d.iloc[held], pair) > BREAK_EVEN
                value[held] = send * (PRICE * z[held] - COST)
            self.scores_[pair] = 1000 * value.mean()
        self.pair_ = max(self.scores_, key=self.scores_.get)
        self.lift_ = self._lift(d, self.pair_)
        self.cells_ = [tuple(int(v) for v in cell) for cell in self.lift_.index[self.lift_ > BREAK_EVEN]]
        return self

    def predict(self, d):
        return self._lookup(self.lift_, d, self.pair_)


class TwoModels:
    """Predict purchase with and without the promotion using two models; the difference is the predicted extra purchase rate."""

    def __init__(self, make):
        self.make = make

    def fit(self, d):
        self.models_ = [self.make().fit(d.loc[d.t == arm, FEATURES], d.loc[d.t == arm, "purchase"]) for arm in (0, 1)]
        return self

    def purchase(self, d):
        return [m.predict_proba(d[FEATURES])[:, 1] for m in self.models_]

    def predict(self, d):
        p0, p1 = self.purchase(d)
        return p1 - p0


def make_gbm():
    return HistGradientBoostingClassifier(**GBM)


def make_logistic():
    columns = make_column_transformer((OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
                                      (StandardScaler(), NUMERIC))
    pairs = PolynomialFeatures(2, interaction_only=True, include_bias=False)
    return make_pipeline(columns, pairs, LogisticRegression(C=0.02, max_iter=2000))


# simplest first: `choose` walks this order
CANDIDATES = {
    "segment rule": SegmentRule,
    "logistic, two models": lambda: TwoModels(make_logistic),
    "boosting, two models": lambda: TwoModels(make_gbm),
}


def top(score, n: int) -> np.ndarray:
    """Contact the n highest scores."""
    mask = np.zeros(len(score), bool)
    mask[np.argsort(-np.asarray(score), kind="stable")[:n]] = True
    return mask


def choose(values: dict[str, np.ndarray]) -> tuple[str, dict]:
    """Return the simplest rule that is not clearly worse than the best one (paired 95% interval includes zero)."""
    best = max(values, key=lambda k: values[k].mean())
    gaps = {k: interval(values[best] - v) for k, v in values.items()}
    return next(k for k in values if k == best or gaps[k]["low"] <= 0), gaps


# ---------------------------------------------------------------- next test
def sample_size(control: float, lift: float, hurdle: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Customers per group so the two-sided 95% interval for the lift clears `hurdle` when the true lift is `lift`.

    The interval is built from the observed rates, so both terms use the spread at the true lift.
    """
    if lift <= hurdle:
        raise ValueError("The true lift must exceed the hurdle")

    treated = control + lift
    variance = treated * (1 - treated) + control * (1 - control)
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(variance * (z / (lift - hurdle)) ** 2))
