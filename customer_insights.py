"""Rebuild the anonymous RFM cube and reconcile published Apriori rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent / "outputs" / "tables"
REPORT = Path(__file__).resolve().parent / "customer_insights.json"
DAYS = [30, 90, 180]
SPEND = [50, 100, 200]
MEASURES = [
    "customers",
    "days",
    "orders",
    "cents",
    "once",
    "twice",
    "frequent",
    "missing",
]


def rfm_cube(orders, profiles):
    """Use notebook section 7. Match cluster profiles independently of label IDs."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    reference = orders.order_purchase_timestamp.max() + pd.Timedelta(days=1)
    buyers = orders.groupby("customer_unique_id").agg(
        days=("order_purchase_timestamp", "max"),
        orders=("order_id", "nunique"),
        value=("payment_value_total", "sum"),
        paid=("payment_value_total", "count"),
    )
    buyers.days = (reference - buyers.days).dt.days
    features = StandardScaler().fit_transform(
        np.log1p(buyers[["days", "orders", "value"]])
    )
    with threadpool_limits(limits=1):
        buyers["label"] = KMeans(
            n_clusters=len(profiles), n_init=20, random_state=42
        ).fit_predict(features)
    names = {}
    for label, group in buyers.groupby("label"):
        match = profiles.loc[
            (profiles.customers == len(group))
            & np.isclose(profiles.total_revenue, group.value.sum(), atol=0.005, rtol=0)
            & np.isclose(profiles.mean_recency, group.days.mean())
            & np.isclose(profiles.mean_frequency, group.orders.mean())
        ]
        if len(match) != 1:
            raise ValueError("K-Means results differ from the published profiles")
        names[label] = match.persona.iloc[0]
    buyers["segment"] = buyers.label.map(names)
    buyers["cents"] = (buyers.value * 100).round().astype(int)
    buyers["r"] = np.searchsorted(DAYS, buyers.days, side="left")
    buyers["m"] = np.searchsorted(np.array(SPEND) * 100, buyers.cents, side="right")
    buyers["customers"] = 1
    buyers["once"] = buyers.orders == 1
    buyers["twice"] = buyers.orders == 2
    buyers["frequent"] = buyers.orders >= 3
    buyers["missing"] = buyers.orders - buyers.paid
    cube = buyers.groupby(["segment", "r", "m"])[MEASURES].sum().reset_index()
    return {
        "reference": str(reference),
        "segments": profiles.persona.tolist(),
        "cells": cube.to_dict("records"),
    }


def basket_pairs(rules, upper_bound):
    """Find the unique integer population consistent with all three support columns.

    The aggregate orders table includes 'unknown'. The notebook removes it before
    requiring two distinct categories. The aggregate count is thus an upper bound.
    """
    supports = rules[["antecedent support", "consequent support", "support"]].to_numpy()
    candidates = np.arange(1, upper_bound + 1)
    counts = candidates[:, None, None] * supports
    valid = candidates[np.all(abs(counts - counts.round()) < 1e-8, axis=(1, 2))]
    if len(valid) != 1:
        raise ValueError(
            "Cannot uniquely recover basket counts from published supports"
        )
    n = int(valid[0])
    directed = {}
    for (_, row), (a, b, both) in zip(
        rules.iterrows(), np.rint(supports * n).astype(int).tolist(), strict=True
    ):
        key = (row.antecedent, row.consequent)
        if key in directed or not (
            0 < both <= min(a, b) <= max(a, b) <= n and a + b - both <= n
        ):
            raise ValueError("Invalid category counts")
        if not np.isclose(both / a, row.confidence) or not np.isclose(
            both * n / (a * b), row.lift
        ):
            raise ValueError("Inconsistent Apriori metrics")
        directed[key] = (a, b, both)
    pairs = []
    for (x, y), (a, b, both) in directed.items():
        if directed.get((y, x)) != (b, a, both):
            raise ValueError("Missing or inconsistent reverse rule")
        if a < b or (a == b and x < y):
            pairs.append(
                {
                    "x": x,
                    "y": y,
                    "a": a,
                    "b": b,
                    "both": both,
                    "lift": both * n / (a * b),
                }
            )
    return {"n": n, "pairs": sorted(pairs, key=lambda p: -p["lift"])}


def build():
    orders = pd.read_csv(
        TABLES / "orders_aggregated.csv",
        parse_dates=["order_purchase_timestamp"],
        usecols=[
            "order_purchase_timestamp",
            "customer_unique_id",
            "order_id",
            "payment_value_total",
            "n_distinct_categories",
        ],
    )
    profiles = pd.read_csv(TABLES / "cluster_profiles.csv")
    rules = pd.read_csv(TABLES / "association_rules.csv")
    return {
        "rfm": rfm_cube(orders, profiles),
        "baskets": basket_pairs(rules, int((orders.n_distinct_categories > 1).sum())),
    }


def select_cells(data, segment=None):
    cube = pd.DataFrame(data["cells"])
    if segment:
        cube = cube.loc[cube.segment == segment]
    grid = pd.MultiIndex.from_product([range(4), range(4)], names=["r", "m"])
    return cube.groupby(["r", "m"])[MEASURES].sum().reindex(grid, fill_value=0)


def direction(pair, n, reverse=False):
    x, y, a, b = pair["x"], pair["y"], pair["a"], pair["b"]
    if reverse:
        x, y, a, b = y, x, b, a
    return {
        "x": x,
        "y": y,
        "a": a,
        "b": b,
        "confidence": pair["both"] / a,
        "base": b / n,
        "support": pair["both"] / n,
        "lift": pair["lift"],
        "both": pair["both"],
    }


if __name__ == "__main__":
    REPORT.write_text(
        json.dumps(build(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
