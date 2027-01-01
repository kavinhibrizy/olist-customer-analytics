"""Reproducible first-order backtest and portable checkout inference.

Run python checkout.py to refresh the model card, coefficients and grouped
holdout results. Nothing from the test period is used to fit the estimator.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/tables/orders_aggregated.csv"
ARTIFACT = ROOT / "checkout_model.json"
# Frozen just before the first test observation of the original notebook.
CUTOFF = pd.Timestamp("2018-01-11 22:58:46")
HORIZON = pd.Timedelta(days=180)
TIME = "order_purchase_timestamp"
DELIVERED = "order_delivered_customer_date"
CUSTOMER = "customer_unique_id"
NUM = ["total_price", "total_freight", "n_items", "payment_installments_max"]
CAT = ["customer_state", "payment_type_main", "main_category"]
FIELDS = NUM + CAT


def first_orders(orders, end):
    """One fully observed first purchase per customer. Break ties by order ID."""
    history = orders.sort_values([CUSTOMER, TIME, "order_id"]).copy()
    history["second"] = history.groupby(CUSTOMER)[TIME].shift(-1)
    first = history.drop_duplicates(CUSTOMER)
    first = first.loc[first[TIME] + HORIZON <= end].copy()
    first["repeat"] = (first.second <= first[TIME] + HORIZON).astype(int)
    return first.sort_values(TIME).reset_index(drop=True)


def cohorts(orders, cutoff=CUTOFF):
    # Learn only from deliveries already confirmed by the simulated fit date.
    snapshot = orders.loc[(orders[TIME] <= cutoff) & (orders[DELIVERED] <= cutoff)]
    train = first_orders(snapshot, cutoff).dropna(subset=FIELDS).reset_index(drop=True)
    eligible = first_orders(orders, orders[TIME].max())
    test = eligible.loc[eligible[TIME] > cutoff].reset_index(drop=True)
    if set(train[CUSTOMER]) & set(test[CUSTOMER]):
        raise ValueError("Overlapping train and holdout customers")
    return train, test


def inputs(frame):
    missing = sorted(set(FIELDS) - set(frame.columns))
    if missing:
        raise ValueError(", ".join(missing))
    x = frame[FIELDS].copy()
    for name in NUM:
        v = pd.to_numeric(x[name], errors="coerce")
        bad = ~np.isfinite(v) | (v < 0)
        if name in ("n_items", "payment_installments_max"):
            bad |= v % 1 != 0
        if name in ("total_price", "n_items"):
            bad |= v <= 0
        if bad.any():
            raise ValueError(name)
        x[name] = np.log1p(v.astype(float))
    for col in CAT:
        values = x[col].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(col)
        x[col] = values.str.upper() if col == "customer_state" else values.str.lower()
    return x


def design(frame, spec):
    x = inputs(frame)
    values = (x[NUM].to_numpy() - spec["center"]) / spec["scale"]
    parts = [values]
    for name in CAT:
        parts.append(
            np.equal.outer(x[name].to_numpy(), spec["levels"][name]).astype(float)
        )
    return np.column_stack(parts)


def score(frame, model):
    """Same transform for batch, live simulation and evaluation."""
    raw = design(frame, model) @ model["weights"] + model["bias"]
    return expit(model["slope"] * raw + model["offset"])


def fit_base(frame):
    from sklearn.linear_model import LogisticRegression

    x = inputs(frame)
    spec = {
        "center": x[NUM].mean().tolist(),
        "scale": x[NUM].std(ddof=0).replace(0, 1).tolist(),
        "levels": {name: sorted(x[name].unique().tolist()) for name in CAT},
    }
    matrix = design(frame, spec)
    estimator = LogisticRegression(
        class_weight="balanced", C=0.05, max_iter=1000, tol=1e-8
    )
    estimator.fit(matrix, frame["repeat"])
    spec.update(
        weights=estimator.coef_[0].tolist(), bias=float(estimator.intercept_[0])
    )
    return spec


def fit(train):
    """Calibrate on cross-fitted logits inside the already mature snapshot."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    y = train["repeat"].to_numpy()
    oof = np.empty(len(y))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    for a, b in folds.split(train, y):
        spec = fit_base(train.iloc[a])
        oof[b] = design(train.iloc[b], spec) @ spec["weights"] + spec["bias"]
    calibration = LogisticRegression(C=1e4, tol=1e-8).fit(oof[:, None], y)
    model = fit_base(train)
    model.update(
        slope=float(calibration.coef_[0, 0]), offset=float(calibration.intercept_[0])
    )
    return model


def evaluate(model, train, test):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    y = test["repeat"].to_numpy()
    p = score(test, model)
    raw = expit(design(test, model) @ model["weights"] + model["bias"])
    baseline = np.full(len(y), train["repeat"].mean())
    metrics = {}
    for name, values in (("baseline", baseline), ("weighted", raw), ("calibrated", p)):
        metrics[name] = {
            "auc": float(roc_auc_score(y, values)),
            "ap": float(average_precision_score(y, values)),
            "brier": float(brier_score_loss(y, values)),
            "mean": float(values.mean()),
        }
    bins = []
    for ix in np.array_split(np.argsort(-p, kind="stable"), 10):
        bins.append(
            {
                "n": len(ix),
                "hits": int(y[ix].sum()),
                "mean": float(p[ix].mean()),
                "low": float(p[ix].min()),
                "high": float(p[ix].max()),
            }
        )
    return {
        "metrics": metrics,
        "deciles": bins,
        "train_n": len(train),
        "train_hits": int(train["repeat"].sum()),
        "n": len(test),
        "hits": int(y.sum()),
        "cutoff": str(CUTOFF),
        "last_train": str(train[TIME].max()),
        "start": str(test[TIME].min()),
        "end": str(test[TIME].max()),
    }


def read_orders(path=SOURCE):
    return pd.read_csv(
        path,
        usecols=FIELDS + [TIME, DELIVERED, CUSTOMER, "order_id"],
        parse_dates=[TIME, DELIVERED],
    )


def build():
    orders = read_orders()
    train, test = cohorts(orders)
    model = fit(train)
    report = evaluate(model, train, test)
    return {
        "model": model,
        "report": report,
        "source_sha256": hashlib.sha256(
            SOURCE.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }


if __name__ == "__main__":
    result = build()
    ARTIFACT.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["report"], indent=2))
