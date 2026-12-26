"""Reproduce from the official Udacity files. No customer data is committed."""
from chart import draw
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/udacity/DSND_Term2/master/portfolio_exercises/Experiments/data/"
FILES = {
    "training.csv": ("4d48190fd0d6a65d3874fa9a9ac79d89007579716366c2cfe140ae999088aa4f", 84534),
    "Test.csv": ("f5607ca0b2f6a6580ee2085659387b45735e81b41cad97c756ba068fcc06a625", 41650)
}
X = [f"V{i}" for i in range(1, 8)]
PRICE, COST, CAP = 10., .15, .25


def load(name):
    digest, n = FILES[name]
    path = ROOT / "data" / name
    path.parent.mkdir(exist_ok=True)
    raw = path.read_bytes() if path.exists() else urlopen(URL + name, timeout=90).read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source bytes: {name}")
    if not path.exists():
        path.write_bytes(raw)
    d = pd.read_csv(path)
    if (len(d) != n or d.ID.nunique() != n or d.isna().any().any()
            or set(d.Promotion) != {"Yes", "No"} or set(d.purchase) != {0, 1}
            or not np.isfinite(d[X]).all().all()):
        raise ValueError("Data contract failed")
    return d.assign(t=d.Promotion.eq("Yes").astype(int))


def effect(d):
    a, b = [d.loc[d.t == t, "purchase"] for t in (1, 0)]
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var()/len(a) + b.var()/len(b))
    return dict(nt=len(a), nc=len(b), buyers_t=a.sum(), buyers_c=b.sum(),
                rate_t=a.mean(), rate_c=b.mean(), lift_pp=100*diff,
                low_pp=100*(diff-1.96*se), high_pp=100*(diff+1.96*se),
                p_value=2*norm.sf(abs(diff/se)))


def allocate(score, cap=CAP, floor=-np.inf):
    """Highest scores first. Stable row order breaks ties independently of outcomes."""
    idx = np.argsort(-score, kind="stable")[:int(len(score)*cap)]
    mask = np.zeros(len(score), bool)
    mask[idx] = score[idx] > floor
    return mask


def pseudo(t, y, p0, p1):
    # Augmented inverse propensity score for an assumed 50/50 randomized trial.
    return p1-p0 + 2*t*(y-p1) - 2*(1-t)*(y-p0)


def interval(values):
    mean = values.mean()*1000
    radius = 1960 * values.std(ddof=1)/np.sqrt(len(values))
    return dict(net_per_1000=mean, low=mean-radius, high=mean+radius)


def run():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    def save(name, rows):
        pd.DataFrame(rows).to_csv(out / (name+".csv"), index=False, float_format="%.8g")

    train, test = map(load, FILES)
    if set(train.ID) & set(test.ID):
        raise ValueError("Overlapping IDs")
    save("experiment", [dict(split=s, **effect(d)) for s, d in
                        [("train", train), ("test", test), ("pooled", pd.concat([train,test]))]])
    a, b = [train.loc[train.t == t, X] for t in (1, 0)]
    smd = (a.mean()-b.mean()) / np.sqrt((a.var()+b.var())/2)
    save("balance", [dict(feature=k, smd=v) for k,v in smd.items()])
    save("segments", [dict(feature=k, level=v, **effect(g))
                      for k in ["V1","V4","V5","V6","V7"] for v,g in train.groupby(k)])
    t, y = test.t.to_numpy(), test.purchase.to_numpy()
    preds, metrics = [], []
    for arm in (0, 1):
        d = train[train.t == arm]
        model = HistGradientBoostingClassifier(max_iter=90, learning_rate=.06,
            max_leaf_nodes=7, min_samples_leaf=250, l2_regularization=3,
            early_stopping=False, random_state=42)
        model.fit(d[X], d.purchase)
        p = model.predict_proba(test[X])[:, 1]
        preds.append(p)
        j = t == arm
        metrics.append(dict(arm=arm, prevalence=y[j].mean(), predicted=p[j].mean(),
            auc=roc_auc_score(y[j],p[j]), avg_precision=average_precision_score(y[j],p[j]),
            brier=brier_score_loss(y[j],p[j])))
    save("prediction", metrics)
    p0, p1 = preds
    tau = p1-p0
    z = pseudo(t,y,p0,p1)
    policies = {"No send": np.zeros(len(t)), "All": np.ones(len(t)),
                "Response": allocate(p1), "Uplift": allocate(tau),
                "Economic": allocate(tau, CAP, COST/PRICE)}
    net = {k:m*(PRICE*z-COST) for k,m in policies.items()}
    save("policies", [dict(policy=k, contacts=int(m.sum()), cost=COST*m.sum(),
                           **interval(net[k])) for k,m in policies.items()])
    save("paired", [dict(comparison=k+" minus "+b, **interval(net[k]-net[b]))
                    for k,b in [("Uplift","Response"),("Economic","All"),("Economic","Response")]])
    save("sensitivity", [dict(value=v, cap=c, contacts=int(m.sum()), **interval(m*(v*z-COST)))
        for v in (5, 7.5, 10) for c in (.1,.25,.5,1.)
        for m in [allocate(tau,c,COST/v)]])
    save("curve", [dict(rank=k, cap=i/20, **interval(allocate(scores,i/20)*(PRICE*z-COST)))
                   for k,scores in [("Response",p1),("Uplift",tau)] for i in range(1,21)])
    # Approximate per-arm size for a two-sided 5% superiority test above break-even.
    base = train.loc[train.t==0,"purchase"].mean()
    null, alt = base+COST/PRICE, base+COST/PRICE+.005
    var = lambda p: p*(1-p)+base*(1-base)
    n = ((norm.ppf(.975)*np.sqrt(var(null))+norm.ppf(.8)*np.sqrt(var(alt)))/.005)**2
    save("pilot", [dict(control=base, null_treated=null, alt_treated=alt,
                        n_per_arm=int(np.ceil(n)))])
    draw(out)
    print((out / "policies.csv").read_text())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
