"""Core inference, feature engineering, and data utilities for the Olist Streamlit app.

Kept free of Streamlit imports so every calculation can be verified independently.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "outputs" / "models"
TABLE_DIR = BASE_DIR / "outputs" / "tables"

NUMERIC_FEATURES = [
    "payment_value_total",
    "total_freight",
    "freight_ratio",
    "n_items",
    "n_distinct_categories",
    "payment_installments_max",
    "delivery_duration_days",
    "delivery_delay_days",
    "is_late_delivery",
    "review_score",
    "distance_km",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
    "product_weight_g",
]

PAYMENT_LABELS = {
    "credit_card": "Credit card",
    "boleto": "Boleto bancário",
    "voucher": "Voucher",
    "debit_card": "Debit card",
}

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

STATE_NAMES = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

FEATURE_LABELS = {
    "payment_value_total": "Payment total (R$)",
    "total_freight": "Shipping freight (R$)",
    "freight_ratio": "Freight-to-price ratio",
    "n_items": "Items in order",
    "n_distinct_categories": "Distinct categories",
    "payment_installments_max": "Installments",
    "delivery_duration_days": "Delivery duration (days)",
    "delivery_delay_days": "Delivery delay (days)",
    "is_late_delivery": "Late delivery flag",
    "review_score": "Review score (stars)",
    "distance_km": "Shipping distance (km)",
    "purchase_dayofweek": "Order day of week",
    "purchase_hour": "Order hour",
    "is_weekend": "Weekend order flag",
    "product_weight_g": "Product weight (g)",
}

MODEL_SHORT_DESC = {
    "Logistic Regression": "Class-weighted linear baseline · highest PR-AUC & ROC-AUC",
    "Hist Gradient Boosting": "Regularized gradient boosting · highest recall at tuned cutoff",
    "Random Forest": "Class-weighted ensemble of trees · captures non-linear splits",
    "ANN (MLP)": "64-32-16 Keras MLP · uses LR scaler approximation",
}

# Verified real orders extracted from outputs/tables/orders_aggregated.csv
CURATED_PRESETS: dict[str, dict[str, Any]] = {
    "SP Perfumery · 5★": {
        "order_id": "a39f565fb24832fec6f96a476444b02b",
        "subtitle": "Guarujá, SP · Fast delivery · Multi-category basket",
        "customer_state": "SP",
        "customer_city": "Guarujá",
        "main_category": "perfumery",
        "payment_type_main": "credit_card",
        "payment_installments_max": 4,
        "total_price": 200.00,
        "total_freight": 27.05,
        "payment_value_total": 227.05,
        "n_items": 2,
        "n_distinct_categories": 2,
        "delivery_duration_days": 5.4,
        "estimated_delivery_days": 28.4,
        "review_score": 5,
        "distance_km": 210.9,
        "product_weight_g": 577,
        "purchase_dayofweek": 2,
        "purchase_hour": 15,
    },
    "BA Late Toys · 1★": {
        "order_id": "4a0f8f97e0cf162aee2d786a0182b3a3",
        "subtitle": "Itabuna, BA · 13.8d late · Boleto payment",
        "customer_state": "BA",
        "customer_city": "itabuna",
        "main_category": "toys",
        "payment_type_main": "boleto",
        "payment_installments_max": 1,
        "total_price": 57.99,
        "total_freight": 22.12,
        "payment_value_total": 80.11,
        "n_items": 1,
        "n_distinct_categories": 1,
        "delivery_duration_days": 36.9,
        "estimated_delivery_days": 23.1,
        "review_score": 1,
        "distance_km": 1042.4,
        "product_weight_g": 318,
        "purchase_dayofweek": 0,
        "purchase_hour": 20,
    },
    "RJ Home · 2 items": {
        "order_id": "c57edd0a24c02e38a5f007804662589b",
        "subtitle": "Rio de Janeiro, RJ · High freight share · 1★ review",
        "customer_state": "RJ",
        "customer_city": "rio de janeiro",
        "main_category": "bed_bath_table",
        "payment_type_main": "credit_card",
        "payment_installments_max": 1,
        "total_price": 27.80,
        "total_freight": 29.04,
        "payment_value_total": 56.84,
        "n_items": 2,
        "n_distinct_categories": 1,
        "delivery_duration_days": 9.7,
        "estimated_delivery_days": 39.1,
        "review_score": 1,
        "distance_km": 576.5,
        "product_weight_g": 500,
        "purchase_dayofweek": 5,
        "purchase_hour": 20,
    },
    "PR Auto · 5 items": {
        "order_id": "95d6357ffe41aa6d2998852a710c70a0",
        "subtitle": "Cambará, PR · Bulk cart · High freight-to-price outlier",
        "customer_state": "PR",
        "customer_city": "cambara",
        "main_category": "auto",
        "payment_type_main": "credit_card",
        "payment_installments_max": 2,
        "total_price": 17.50,
        "total_freight": 91.15,
        "payment_value_total": 108.65,
        "n_items": 5,
        "n_distinct_categories": 1,
        "delivery_duration_days": 15.8,
        "estimated_delivery_days": 35.2,
        "review_score": 5,
        "distance_km": 336.1,
        "product_weight_g": 250,
        "purchase_dayofweek": 2,
        "purchase_hour": 18,
    },
}

DEFAULT_CATEGORIES = [
    "perfumery",
    "health_beauty",
    "bed_bath_table",
    "furniture_decor",
    "sports_leisure",
    "computers_accessories",
    "housewares",
    "watches_gifts",
    "telephony",
    "auto",
    "toys",
    "baby",
    "cool_stuff",
    "garden_tools",
    "home_confort",
    "home_construction",
    "construction_tools_lights",
    "electronics",
    "pet_shop",
]

BATCH_TEMPLATE_COLS = [
    "order_id",
    "customer_state",
    "main_category",
    "payment_type_main",
    "payment_installments_max",
    "total_price",
    "total_freight",
    "payment_value_total",
    "n_items",
    "n_distinct_categories",
    "delivery_duration_days",
    "estimated_delivery_days",
    "review_score",
    "distance_km",
    "product_weight_g",
    "purchase_dayofweek",
    "purchase_hour",
]


def format_category(slug: str) -> str:
    special = {
        "bed_bath_table": "Bed, Bath & Table",
        "health_beauty": "Health & Beauty",
        "sports_leisure": "Sports & Leisure",
        "computers_accessories": "Computers & Accessories",
        "furniture_decor": "Furniture & Decor",
        "watches_gifts": "Watches & Gifts",
        "home_confort": "Home Comfort",
        "construction_tools_lights": "Construction Tools & Lights",
        "cool_stuff": "Cool Stuff",
        "garden_tools": "Garden Tools",
        "home_construction": "Home Construction",
        "pet_shop": "Pet Shop",
    }
    if slug in special:
        return special[slug]
    return slug.replace("_", " ").title()


def format_brl(value: float) -> str:
    return f"R$ {value:,.2f}"


def human_feature_name(col: str) -> str:
    if col in FEATURE_LABELS:
        return FEATURE_LABELS[col]
    if col.startswith("customer_state_"):
        st_code = col.replace("customer_state_", "")
        return f"State: {st_code}"
    if col.startswith("payment_type_main_"):
        pay = col.replace("payment_type_main_", "")
        return f"Payment: {PAYMENT_LABELS.get(pay, pay.replace('_', ' ').title())}"
    return col.replace("_", " ").title()


def has_tensorflow() -> bool:
    return importlib.util.find_spec("tensorflow") is not None


def load_model_bundle(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    """Load saved sklearn pipelines, metadata, and optional Keras ANN."""
    metadata = joblib.load(model_dir / "model_metadata.joblib")
    features = list(metadata["features"])
    thresholds = {k: float(v) for k, v in metadata["thresholds"].items()}

    model_specs = [
        ("Logistic Regression", "logistic_regression.joblib"),
        ("Hist Gradient Boosting", "hist_gradient_boosting.joblib"),
        ("Random Forest", "random_forest.joblib"),
    ]
    models: dict[str, Any] = {}
    for name, filename in model_specs:
        path = model_dir / filename
        if path.exists():
            models[name] = joblib.load(path)

    ann_model = None
    ann_status = "not_found"
    ann_path = model_dir / "ann_repeat_purchase.keras"
    if ann_path.exists():
        if has_tensorflow():
            try:
                from tensorflow import keras  # type: ignore

                ann_model = keras.models.load_model(ann_path)
                ann_status = "loaded"
            except Exception as exc:  # pragma: no cover - runtime guard
                ann_status = f"load_error: {exc}"
        else:
            ann_status = "tensorflow_missing"

    return {
        "features": features,
        "thresholds": thresholds,
        "trained_on": metadata.get("trained_on", "unknown"),
        "models": models,
        "ann_model": ann_model,
        "ann_status": ann_status,
        "sklearn_version": sklearn.__version__,
    }


def load_analytics_tables(table_dir: Path = TABLE_DIR) -> dict[str, pd.DataFrame]:
    names = {
        "model_comparison": "model_comparison.csv",
        "holdout_metrics": "classification_holdout_metrics.csv",
        "lift_table": "classification_lift_table.csv",
        "cluster_profiles": "cluster_profiles.csv",
        "segment_strategy": "segment_strategy.csv",
        "association_rules": "association_rules.csv",
        "regression_results": "regression_results.csv",
        "recommendations": "business_recommendations.csv",
        "reproducibility": "reproducibility_record.csv",
    }
    tables: dict[str, pd.DataFrame] = {}
    for key, filename in names.items():
        path = table_dir / filename
        if path.exists():
            tables[key] = pd.read_csv(path)
    return tables


def load_order_reference(table_dir: Path = TABLE_DIR) -> dict[str, Any]:
    """Read compact reference stats and a sample pool from orders_aggregated.csv."""
    path = table_dir / "orders_aggregated.csv"
    if not path.exists():
        return {
            "available": False,
            "state_stats": {},
            "category_stats": {},
            "categories": DEFAULT_CATEGORIES,
            "kpis": {},
            "sample_pool": pd.DataFrame(),
        }

    usecols = [
        "order_id",
        "customer_unique_id",
        "customer_state",
        "customer_city",
        "main_category",
        "payment_type_main",
        "payment_installments_max",
        "total_price",
        "total_freight",
        "payment_value_total",
        "n_items",
        "n_distinct_categories",
        "delivery_duration_days",
        "estimated_delivery_days",
        "delivery_delay_days",
        "is_late_delivery",
        "review_score",
        "distance_km",
        "product_weight_g",
        "purchase_dayofweek",
        "purchase_hour",
    ]
    df = pd.read_csv(path, usecols=usecols)

    purchase_freq = df.groupby("customer_unique_id")["order_id"].count()
    kpis = {
        "orders": int(len(df)),
        "customers": int(df["customer_unique_id"].nunique()),
        "revenue_brl": float(df["payment_value_total"].sum()),
        "aov_brl": float(df["payment_value_total"].mean()),
        "repeat_rate_pct": float((purchase_freq > 1).mean() * 100.0),
        "late_rate_pct": float(df["is_late_delivery"].mean() * 100.0),
        "avg_review": float(df["review_score"].mean()),
        "avg_delivery_days": float(df["delivery_duration_days"].mean()),
    }

    st_df = (
        df.groupby("customer_state")
        .agg(
            orders=("order_id", "count"),
            city=("customer_city", lambda s: s.mode().iloc[0] if not s.mode().empty else ""),
            med_dist=("distance_km", "median"),
            med_deliv=("delivery_duration_days", "median"),
            med_est=("estimated_delivery_days", "median"),
            med_freight=("total_freight", "median"),
            late_pct=("is_late_delivery", lambda s: float(s.mean() * 100.0)),
        )
        .round(2)
    )
    state_stats = st_df.to_dict(orient="index")

    cat_df = (
        df.dropna(subset=["main_category"])
        .groupby("main_category")
        .agg(
            orders=("order_id", "count"),
            med_price=("total_price", "median"),
            med_freight=("total_freight", "median"),
            med_weight=("product_weight_g", "median"),
        )
        .sort_values("orders", ascending=False)
        .round(2)
    )
    category_stats = cat_df.to_dict(orient="index")
    categories = list(cat_df.index[:30])
    for must_have in DEFAULT_CATEGORIES:
        if must_have in category_stats and must_have not in categories:
            categories.append(must_have)

    clean_pool = df.dropna(
        subset=[
            "customer_state",
            "main_category",
            "payment_type_main",
            "review_score",
            "distance_km",
            "product_weight_g",
            "delivery_duration_days",
            "estimated_delivery_days",
        ]
    )
    sample_pool = clean_pool.drop(columns=["customer_unique_id"]).sample(
        min(400, len(clean_pool)), random_state=42
    ).reset_index(drop=True)

    return {
        "available": True,
        "state_stats": state_stats,
        "category_stats": category_stats,
        "categories": categories,
        "kpis": kpis,
        "sample_pool": sample_pool,
    }


def compute_derived_fields(order: dict[str, Any]) -> dict[str, float]:
    total_price = max(float(order["total_price"]), 0.01)
    total_freight = max(float(order["total_freight"]), 0.0)
    freight_ratio = total_freight / total_price
    delivery_duration = float(order["delivery_duration_days"])
    estimated_days = float(order["estimated_delivery_days"])
    delivery_delay = delivery_duration - estimated_days
    is_late = 1 if delivery_delay > 0 else 0
    dow = int(order["purchase_dayofweek"])
    is_weekend = 1 if dow in (5, 6) else 0
    payment_total = float(order.get("payment_value_total", total_price + total_freight))
    return {
        "freight_ratio": freight_ratio,
        "delivery_delay_days": delivery_delay,
        "is_late_delivery": float(is_late),
        "is_weekend": float(is_weekend),
        "payment_value_total": payment_total,
    }


def build_feature_row(order: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Construct the exact 1-row feature matrix expected by the saved Olist models."""
    derived = compute_derived_fields(order)
    row: dict[str, float] = {col: 0.0 for col in feature_names}
    values = {
        "payment_value_total": derived["payment_value_total"],
        "total_freight": float(order["total_freight"]),
        "freight_ratio": derived["freight_ratio"],
        "n_items": float(order["n_items"]),
        "n_distinct_categories": float(order["n_distinct_categories"]),
        "payment_installments_max": float(order["payment_installments_max"]),
        "delivery_duration_days": float(order["delivery_duration_days"]),
        "delivery_delay_days": derived["delivery_delay_days"],
        "is_late_delivery": derived["is_late_delivery"],
        "review_score": float(order["review_score"]),
        "distance_km": float(order["distance_km"]),
        "purchase_dayofweek": float(order["purchase_dayofweek"]),
        "purchase_hour": float(order["purchase_hour"]),
        "is_weekend": derived["is_weekend"],
        "product_weight_g": float(order["product_weight_g"]),
    }
    for key, val in values.items():
        if key in row:
            row[key] = val

    pay_col = f"payment_type_main_{str(order['payment_type_main']).strip().lower()}"
    if pay_col in row:
        row[pay_col] = 1.0

    state_col = f"customer_state_{str(order['customer_state']).strip().upper()}"
    if state_col in row:
        row[state_col] = 1.0

    return pd.DataFrame([row], columns=feature_names)


def build_feature_frame(df: pd.DataFrame, feature_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized batch featurization returning (X_model, enriched_display_df)."""
    work = df.copy()

    # Numeric coercion with safe defaults where optional derived columns are absent
    total_price = pd.to_numeric(work.get("total_price"), errors="coerce")
    total_freight = pd.to_numeric(work.get("total_freight"), errors="coerce").fillna(0.0)
    if "payment_value_total" in work.columns:
        pay_total = pd.to_numeric(work["payment_value_total"], errors="coerce")
        if total_price is not None:
            pay_total = pay_total.fillna(total_price + total_freight)
    else:
        pay_total = (total_price.fillna(0.0) + total_freight) if total_price is not None else total_freight
    work["payment_value_total"] = pay_total

    if "freight_ratio" in work.columns:
        fr = pd.to_numeric(work["freight_ratio"], errors="coerce")
    else:
        fr = pd.Series(np.nan, index=work.index, dtype=float)
    if total_price is not None:
        denom = total_price.where(total_price > 0.01, np.nan)
        fr = fr.fillna(total_freight / denom)
    work["freight_ratio"] = fr

    dur = pd.to_numeric(work.get("delivery_duration_days"), errors="coerce")
    if "delivery_delay_days" in work.columns:
        delay = pd.to_numeric(work["delivery_delay_days"], errors="coerce")
    else:
        delay = pd.Series(np.nan, index=work.index, dtype=float)
    if "estimated_delivery_days" in work.columns:
        est = pd.to_numeric(work["estimated_delivery_days"], errors="coerce")
        delay = delay.fillna(dur - est)
    work["delivery_delay_days"] = delay

    if "is_late_delivery" in work.columns:
        late = pd.to_numeric(work["is_late_delivery"], errors="coerce").fillna((delay > 0).astype(float))
    else:
        late = (delay > 0).astype(float)
    work["is_late_delivery"] = late.where(delay.notna() | ("is_late_delivery" in work.columns), 0.0)

    dow = pd.to_numeric(work.get("purchase_dayofweek"), errors="coerce")
    if "is_weekend" in work.columns:
        wknd = pd.to_numeric(work["is_weekend"], errors="coerce").fillna(dow.isin([5, 6]).astype(float))
    else:
        wknd = dow.isin([5, 6]).astype(float)
    work["is_weekend"] = wknd

    X = pd.DataFrame(0.0, index=work.index, columns=feature_names)
    for col in NUMERIC_FEATURES:
        if col in X.columns and col in work.columns:
            X[col] = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)

    if "payment_type_main" in work.columns:
        pay_norm = work["payment_type_main"].astype(str).str.strip().str.lower()
        for val in pay_norm.unique():
            dummy = f"payment_type_main_{val}"
            if dummy in X.columns:
                X.loc[pay_norm == val, dummy] = 1.0

    if "customer_state" in work.columns:
        st_norm = work["customer_state"].astype(str).str.strip().str.upper()
        for val in st_norm.unique():
            dummy = f"customer_state_{val}"
            if dummy in X.columns:
                X.loc[st_norm == val, dummy] = 1.0

    return X, work


def predict_all_models(X: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}
    for name, pipeline in bundle["models"].items():
        preds[name] = np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)

    ann = bundle.get("ann_model")
    lr = bundle["models"].get("Logistic Regression")
    if ann is not None and lr is not None:
        X_ann = lr.named_steps["scaler"].transform(lr.named_steps["imputer"].transform(X))
        preds["ANN (MLP)"] = np.asarray(ann.predict(X_ann, verbose=0).ravel(), dtype=float)
    return preds


def explain_lr_contributions(
    X_row: pd.DataFrame, lr_pipeline: Any, feature_names: list[str], top_k: int = 8
) -> tuple[pd.DataFrame, float, float]:
    """Compute exact standardized log-odds contributions for Logistic Regression."""
    imputer = lr_pipeline.named_steps["imputer"]
    scaler = lr_pipeline.named_steps["scaler"]
    clf = lr_pipeline.named_steps["model"]

    x_imp = imputer.transform(X_row)
    z = (x_imp[0] - scaler.mean_) / scaler.scale_
    contribs = z * clf.coef_[0]
    intercept = float(clf.intercept_[0])
    total_logit = float(intercept + contribs.sum())

    rows = []
    for col, raw_val, z_val, c_val in zip(feature_names, x_imp[0], z, contribs):
        # Hide inactive one-hot columns unless they meaningfully shift baseline
        is_onehot = col.startswith("customer_state_") or col.startswith("payment_type_main_")
        if is_onehot and raw_val == 0.0:
            continue
        rows.append(
            {
                "feature": col,
                "label": human_feature_name(col),
                "raw_value": float(raw_val),
                "z_score": float(z_val),
                "contribution": float(c_val),
                "direction": "Increases score" if c_val >= 0 else "Lowers score",
            }
        )

    df_c = pd.DataFrame(rows)
    if not df_c.empty:
        df_c["abs_c"] = df_c["contribution"].abs()
        df_c = df_c.sort_values("abs_c", ascending=False).head(top_k).drop(columns=["abs_c"])
        df_c = df_c.sort_values("contribution", ascending=True).reset_index(drop=True)
    return df_c, intercept, total_logit


def estimate_decile(prob: float, lift_df: pd.DataFrame | None) -> dict[str, Any] | None:
    """Assign closest holdout propensity decile based on saved mean_probability."""
    if lift_df is None or lift_df.empty:
        return None
    df_sorted = lift_df.sort_values("decile").reset_index(drop=True)
    means = df_sorted["mean_probability"].to_numpy(dtype=float)
    idx = int(np.argmin(np.abs(means - prob)))
    row = df_sorted.iloc[idx]
    return {
        "decile": int(row["decile"]),
        "lift": float(row["lift"]),
        "repeat_rate_pct": float(row["repeat_rate_pct"]),
        "cumulative_capture_pct": float(row["cumulative_capture_pct"]),
        "mean_probability": float(row["mean_probability"]),
    }


def get_cross_sell_rules(category: str, rules_df: pd.DataFrame | None, limit: int = 3) -> pd.DataFrame:
    if rules_df is None or rules_df.empty or not category:
        return pd.DataFrame()
    matched = rules_df[rules_df["antecedent"] == category].copy()
    if matched.empty:
        return pd.DataFrame()
    return matched.sort_values(["lift", "confidence"], ascending=False).head(limit).reset_index(drop=True)


def recommend_action(
    primary_score: float,
    primary_threshold: float,
    is_late: bool,
    delivery_delay: float,
    review_score: int,
) -> dict[str, str]:
    """Return a concise, practical retention action based on score and post-delivery state."""
    above = primary_score >= primary_threshold
    if is_late and review_score <= 2:
        return {
            "tone": "alert",
            "title": "Service recovery first",
            "body": (
                f"Order arrived {delivery_delay:.1f} days late with a {review_score}-star review. "
                "Send an apology and shipping-credit follow-up before pitching a repeat-order offer."
            ),
            "channel": "Support email · Priority queue",
        }
    if above:
        return {
            "tone": "positive",
            "title": "Target with second-order incentive",
            "body": (
                f"Score ({primary_score:.3f}) clears the tuned cutoff ({primary_threshold:.3f}). "
                "Include this buyer in the 30-day second-purchase voucher campaign."
            ),
            "channel": "CRM voucher · Within 30 days",
        }
    if is_late:
        return {
            "tone": "caution",
            "title": "Monitor delivery satisfaction",
            "body": (
                f"Score sits below the targeting cutoff, but delivery missed the promise by {delivery_delay:.1f} days. "
                "Send a proactive check-in rather than a discount."
            ),
            "channel": "Automated status email · No discount",
        }
    return {
        "tone": "neutral",
        "title": "Standard lifecycle nurture",
        "body": (
            f"Score ({primary_score:.3f}) is below the tuned cutoff ({primary_threshold:.3f}). "
            "Keep on low-cost category newsletter or cross-sell email rather than paid voucher spend."
        ),
        "channel": "Low-cost email · Hold discount",
    }
