"""Checkout-time delivery backtest and campaign break-even arithmetic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "delivery_model.json"
SOURCE = ROOT / "outputs/tables/orders_aggregated.csv"
BUY = "order_purchase_timestamp"
DUE = "order_estimated_delivery_date"
ARRIVE = "order_delivered_customer_date"
CUTOFF = pd.Timestamp("2018-05-01")
NUM = ["promise_days", "distance_km", "total_freight", "n_items"]
STATE = "customer_state"
FIELDS = NUM + [STATE]


def delivery_split(orders):
    # Midnight in Olist represents a promised calendar date.
    df = orders.dropna(subset=[BUY, DUE, ARRIVE, STATE, *NUM[1:]]).copy()
    df["promise_days"] = (df[DUE].dt.normalize() - df[BUY].dt.normalize()).dt.days
    df["late"] = (df[ARRIVE].dt.normalize() > df[DUE].dt.normalize()).astype(int)
    # Once the promised day has passed, late status is known even if still in transit.
    train = df.loc[(df[BUY] < CUTOFF) & (df[DUE] < CUTOFF)]
    test = df.loc[df[BUY] >= CUTOFF]
    return train, test


def design(frame, model):
    values = frame[NUM].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values[:, [0, 3]] < 1).any()
    ):
        raise ValueError("Check order quantities, distance, freight and promise")
    if not frame[STATE].isin(model["states"]).all():
        raise ValueError("Unseen destination")
    z = (np.log1p(values) - model["center"]) / model["scale"]
    states = np.equal.outer(frame[STATE].to_numpy(dtype=str), model["states"])
    return np.column_stack([z, states])


def fit_delivery(train):
    from sklearn.linear_model import LogisticRegression

    x = np.log1p(train[NUM].astype(float))
    model = {
        "center": x.mean().tolist(),
        "scale": x.std(ddof=0).replace(0, 1).tolist(),
        "states": sorted(train[STATE].unique().tolist()),
    }
    clf = LogisticRegression(
        C=0.5, solver="newton-cholesky", max_iter=100, tol=1e-10
    ).fit(design(train, model), train.late)
    model.update(weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]))
    return model


def predict_delivery(frame, model):
    return expit(design(frame, model) @ model["weights"] + model["bias"])


def calibration_windows(test):
    """May–June purchases, a July follow-up buffer, then an August evaluation."""
    freeze = pd.Timestamp("2018-08-01")
    early = test.loc[
        test[BUY].between(CUTOFF, pd.Timestamp("2018-07-01"), inclusive="left")
    ]
    calibration = early.loc[early[DUE] < freeze]
    august = test.loc[test[BUY] >= freeze]
    return calibration, august, len(early) - len(calibration)


def calibration_report(test, model):
    """Fit both maps without any August labels. Compare on the same later orders."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    cal, august, excluded = calibration_windows(test)

    def logits(x):
        return design(x, model) @ model["weights"] + model["bias"]

    x = logits(cal)
    z = logits(august)
    sigmoid = LogisticRegression(C=1e4, solver="newton-cholesky", tol=1e-10).fit(
        x[:, None], cal.late
    )
    cuts = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    membership = np.searchsorted(cuts, x)
    rates = np.array([cal.late.to_numpy()[membership == i].mean() for i in range(5)])
    y = august.late.to_numpy()
    scores = {
        "constant": np.full(len(z), cal.late.mean()),
        "raw": expit(z),
        "sigmoid": sigmoid.predict_proba(z[:, None])[:, 1],
        "binned": rates[np.searchsorted(cuts, z)],
    }
    return {
        "fit_n": len(cal),
        "fit_late": int(cal.late.sum()),
        "excluded": excluded,
        "n": len(y),
        "late": int(y.sum()),
        "methods": {
            key: {
                "mean": float(v.mean()),
                "brier": float(brier_score_loss(y, v)),
                "auc": float(roc_auc_score(y, v)),
                "ap": float(average_precision_score(y, v)),
            }
            for key, v in scores.items()
        },
    }


def build():
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    dates = [BUY, DUE, ARRIVE]
    orders = pd.read_csv(SOURCE, parse_dates=dates, usecols=dates + FIELDS[1:])
    train, test = delivery_split(orders)
    model = fit_delivery(train)
    p = predict_delivery(test, model)
    y = test.late.to_numpy()

    def metrics(values):
        return {
            "auc": float(roc_auc_score(y, values)),
            "ap": float(average_precision_score(y, values)),
            "brier": float(brier_score_loss(y, values)),
        }

    bands = []
    for ix in np.array_split(np.argsort(p, kind="stable"), 5):
        bands.append(
            {
                "n": len(ix),
                "late": int(y[ix].sum()),
                "prediction": float(p[ix].mean()),
                "low": float(p[ix].min()),
                "high": float(p[ix].max()),
            }
        )
    groups = []
    for month, g in test.assign(pred=p).groupby(test[BUY].dt.strftime("%Y-%m")):
        groups.append(
            {
                "month": month,
                "n": len(g),
                "late": int(g.late.sum()),
                "prediction": float(g.pred.mean()),
            }
        )
    return {
        "model": model,
        "train_n": len(train),
        "calibration": calibration_report(test, model),
        "start": str(test[BUY].min().date()),
        "end": str(test[BUY].max().date()),
        "train_rate": float(train.late.mean()),
        "n": len(y),
        "late": int(y.sum()),
        "mean": float(p.mean()),
        "months": groups,
        "bands": bands,
        "metrics": metrics(p),
        "baseline": metrics(np.full(len(y), train.late.mean())),
    }


def campaign(report, deciles, contact, voucher, margin, budget):
    """All financial inputs and totals in BRL cents. No causal response assumed.

    Reserve one voucher per contacted customer for the hard budget cap.
    At break-even, include the cost of discounting historical repeaters too.
    """
    if (
        not 0 <= deciles <= len(report["deciles"])
        or min(contact, voucher, margin, budget) < 0
    ):
        raise ValueError("Invalid campaign inputs")
    selected = report["deciles"][:deciles]
    n = sum(d["n"] for d in selected)
    hits = sum(d["hits"] for d in selected)
    reserve = n * (contact + voucher)
    cost = n * contact + hits * voucher
    net = margin - voucher
    needed = 0 if cost == 0 else ((cost + net - 1) // net if net > 0 else None)
    feasible = needed is not None and needed <= n - hits
    return {
        "n": n,
        "hits": hits,
        "reserve": reserve,
        "within": reserve <= budget,
        "cost": cost,
        "needed": needed,
        "feasible": feasible,
        "remaining": budget - reserve,
    }


if __name__ == "__main__":
    REPORT.write_text(
        json.dumps(build(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
