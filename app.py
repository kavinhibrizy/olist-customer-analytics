"""Olist Seller Intelligence — Bilingual (ID / EN) Marketplace Order Retention Console."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from olist_core import (
    BATCH_TEMPLATE_COLS,
    CURATED_PRESETS,
    STATE_NAMES,
    build_feature_frame,
    build_feature_row,
    compute_derived_fields,
    estimate_decile,
    explain_lr_contributions,
    format_brl,
    format_category,
    get_cross_sell_rules,
    load_analytics_tables,
    load_model_bundle,
    load_order_reference,
    predict_all_models,
)
from olist_i18n import (
    DAY_NAMES_I18N,
    LANG_OPTIONS,
    MODEL_SHORT_DESC_I18N,
    PAYMENT_LABELS_I18N,
    PRESET_SUBTITLES_I18N,
    RECOMMENDATIONS_ID,
    SEGMENT_STRATEGY_I18N,
    SHORT_PAY_I18N,
    human_feature_name_i18n,
    tr,
)

# ---------------------------------------------------------------------------
# Page setup & authentic Olist visual theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Olist Seller Intelligence",
    page_icon="O",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OLIST_BLUE = "#0C29D0"
OLIST_BLUE_DARK = "#091EA3"
INK = "#101828"
INK_SUB = "#475467"
MUTED = "#667085"
BORDER = "#E4E7EC"
SURFACE = "#FFFFFF"
CANVAS = "#F5F6FA"
GREEN = "#067647"
GREEN_BG = "#ECFDF3"
GREEN_BD = "#ABEFC6"
AMBER = "#B54708"
AMBER_BG = "#FFFAEB"
AMBER_BD = "#FEDF89"
RED = "#B42318"
RED_BG = "#FEF3F2"
RED_BD = "#FECDCA"


def render_html(markup: str) -> None:
    """Strip indentation so Streamlit never treats HTML fragments as code blocks."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css() -> None:
    render_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {INK};
        }}
        .stApp {{ background-color: {CANVAS}; }}
        #MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; height: 0; }}
        header[data-testid="stHeader"] {{ background: transparent; height: 0; min-height: 0; }}
        .block-container {{
            max-width: 1280px;
            padding: 1.15rem 1.5rem 3rem 1.5rem;
        }}

        /* Top storefront bar */
        .olist-topbar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.85rem 1.2rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }}
        .olist-brand {{ display: flex; align-items: center; gap: 0.72rem; }}
        .olist-wordmark {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.04em;
            color: {OLIST_BLUE};
            line-height: 1;
        }}
        .olist-divider {{ width: 1px; height: 22px; background: {BORDER}; }}
        .olist-subtitle {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {INK};
            letter-spacing: -0.01em;
        }}
        .olist-subnote {{ font-size: 0.75rem; color: {MUTED}; margin-top: 1px; }}
        .olist-meta-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.15rem;
            align-items: center;
        }}
        .olist-meta-item {{ text-align: right; }}
        .olist-meta-val {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {INK};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .olist-meta-lbl {{
            font-size: 0.67rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
        }}

        /* Tabs */
        [data-baseweb="tab-list"] {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0 0.75rem;
            gap: 0.5rem;
            margin-bottom: 1.05rem;
        }}
        [data-baseweb="tab"] {{
            height: 44px;
            padding: 0 0.9rem;
            font-size: 0.87rem;
            font-weight: 500;
            color: {INK_SUB};
            background: transparent;
            border: none;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{ color: {OLIST_BLUE}; font-weight: 600; }}
        [data-baseweb="tab-highlight"] {{ background-color: {OLIST_BLUE}; height: 2px; }}

        /* Bordered card wrappers */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
        }}

        /* Section headers & plain-language guides */
        .sec-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            padding-bottom: 0.55rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #F0F2F5;
        }}
        .sec-title {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {INK};
            letter-spacing: -0.01em;
        }}
        .sec-num {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {OLIST_BLUE};
            letter-spacing: 0.04em;
            margin-right: 0.45rem;
            font-variant-numeric: tabular-nums;
        }}
        .sec-hint {{ font-size: 0.74rem; color: {MUTED}; }}
        .sec-guide {{
            font-size: 0.77rem;
            color: {INK_SUB};
            line-height: 1.48;
            margin: -0.35rem 0 0.72rem 0;
        }}
        .sec-guide strong {{ color: {INK}; }}

        .guide-steps {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-left: 3px solid {OLIST_BLUE};
            border-radius: 10px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.85rem;
        }}
        .guide-step {{ display: flex; align-items: flex-start; gap: 0.55rem; }}
        .guide-step-num {{
            flex: 0 0 20px;
            width: 20px;
            height: 20px;
            border-radius: 999px;
            background: #EEF2FF;
            color: {OLIST_BLUE};
            font-size: 0.72rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-top: 1px;
        }}
        .guide-step-title {{ font-size: 0.79rem; font-weight: 600; color: {INK}; line-height: 1.25; }}
        .guide-step-desc {{ font-size: 0.73rem; color: {INK_SUB}; line-height: 1.4; margin-top: 2px; }}
        .guide-note {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-left: 3px solid {OLIST_BLUE};
            border-radius: 10px;
            padding: 0.68rem 1rem;
            margin-bottom: 0.85rem;
            font-size: 0.8rem;
            color: {INK_SUB};
            line-height: 1.48;
        }}
        .guide-note strong {{ color: {INK}; }}
        .preset-caption {{ font-size: 0.74rem; color: {MUTED}; margin: 0.1rem 0 0.35rem 0; }}

        /* Inline summary & status strips */
        .inline-summary {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            margin-top: 0.4rem;
        }}
        .inline-kv-lbl {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
            font-weight: 500;
        }}
        .inline-kv-val {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {INK};
            font-variant-numeric: tabular-nums;
        }}
        .pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            line-height: 1.25;
            white-space: nowrap;
        }}
        .pill-green {{ background: {GREEN_BG}; color: {GREEN}; border: 1px solid {GREEN_BD}; }}
        .pill-amber {{ background: {AMBER_BG}; color: {AMBER}; border: 1px solid {AMBER_BD}; }}
        .pill-red {{ background: {RED_BG}; color: {RED}; border: 1px solid {RED_BD}; }}
        .pill-blue {{ background: #EEF2FF; color: {OLIST_BLUE}; border: 1px solid #C7D2FE; }}
        .pill-neutral {{ background: #F2F4F7; color: #344054; border: 1px solid #D0D5DD; }}

        .ship-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            border-radius: 8px;
            padding: 0.6rem 0.85rem;
            margin-top: 0.45rem;
            font-size: 0.8rem;
        }}
        .ship-strip-green {{ background: {GREEN_BG}; border: 1px solid {GREEN_BD}; color: {GREEN}; }}
        .ship-strip-amber {{ background: {AMBER_BG}; border: 1px solid {AMBER_BD}; color: {AMBER}; }}
        .ship-strip-red {{ background: {RED_BG}; border: 1px solid {RED_BD}; color: {RED}; }}

        /* Receipt card */
        .receipt-top {{
            border-top: 3px solid {OLIST_BLUE};
            margin: -1.05rem -1.05rem 0.85rem -1.05rem;
            padding: 0.9rem 1.05rem 0.75rem 1.05rem;
            border-bottom: 1px dashed #D0D5DD;
            background: #FCFDFF;
            border-top-left-radius: 11px;
            border-top-right-radius: 11px;
        }}
        .receipt-id {{
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {MUTED};
            font-variant-numeric: tabular-nums;
        }}
        .receipt-price {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {INK};
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
        }}
        .score-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
            margin-bottom: 0.3rem;
        }}
        .score-hero {{
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 0.75rem;
            margin: 0.3rem 0 0.75rem 0;
        }}
        .score-num {{
            font-size: 2.35rem;
            font-weight: 700;
            letter-spacing: -0.04em;
            color: {INK};
            line-height: 1;
            font-variant-numeric: tabular-nums;
        }}
        .receipt-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.5rem;
            margin: 0.7rem 0 0.8rem 0;
        }}
        .receipt-cell {{
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.55rem 0.65rem;
        }}
        .receipt-cell-lbl {{
            font-size: 0.67rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
            font-weight: 500;
        }}
        .receipt-cell-val {{
            font-size: 1rem;
            font-weight: 700;
            color: {INK};
            margin-top: 0.12rem;
            font-variant-numeric: tabular-nums;
        }}
        .receipt-cell-sub {{ font-size: 0.69rem; color: {INK_SUB}; margin-top: 1px; }}
        .receipt-legend {{
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            margin: -0.3rem 0 0.7rem 0;
            font-size: 0.715rem;
            color: {INK_SUB};
            line-height: 1.48;
        }}
        .receipt-legend strong {{ color: {INK}; }}

        .action-box {{ border-radius: 8px; padding: 0.75rem 0.9rem; margin: 0.2rem 0 0.75rem 0; }}
        .action-positive {{ background: #EEF2FF; border: 1px solid #C7D2FE; }}
        .action-alert {{ background: {RED_BG}; border: 1px solid {RED_BD}; }}
        .action-caution {{ background: {AMBER_BG}; border: 1px solid {AMBER_BD}; }}
        .action-neutral {{ background: #F9FAFB; border: 1px solid #EAECF0; }}
        .action-head {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.25rem 0.6rem;
            margin-bottom: 0.3rem;
        }}
        .action-title {{ font-size: 0.84rem; font-weight: 600; color: {INK}; }}
        .action-channel {{ font-size: 0.7rem; font-weight: 500; color: {INK_SUB}; white-space: nowrap; }}
        .action-body {{ font-size: 0.79rem; line-height: 1.45; color: #344054; }}

        /* Cross-sell, KPI, persona & recommendation cards */
        .xsell-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 0.6rem;
            margin-top: 0.45rem;
        }}
        .xsell-card {{
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
        }}
        .xsell-cat {{ font-size: 0.84rem; font-weight: 600; color: {INK}; margin-bottom: 0.25rem; }}
        .xsell-stats {{ font-size: 0.73rem; color: {INK_SUB}; font-variant-numeric: tabular-nums; }}

        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 1rem;
        }}
        .kpi-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }}
        .kpi-lbl {{
            font-size: 0.71rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
        }}
        .kpi-val {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {INK};
            letter-spacing: -0.02em;
            margin-top: 0.15rem;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{ font-size: 0.74rem; color: {INK_SUB}; margin-top: 0.15rem; }}

        .persona-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
        }}
        .persona-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem; }}
        .persona-name {{ font-size: 0.96rem; font-weight: 700; color: {INK}; }}
        .persona-metrics {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem;
            margin: 0.65rem 0;
            padding: 0.55rem 0;
            border-top: 1px solid #F0F2F5;
            border-bottom: 1px solid #F0F2F5;
            font-variant-numeric: tabular-nums;
        }}
        .persona-m-lbl {{ font-size: 0.68rem; color: {MUTED}; text-transform: uppercase; letter-spacing: 0.03em; }}
        .persona-m-val {{ font-size: 0.86rem; font-weight: 600; color: {INK}; }}
        .persona-act {{ font-size: 0.78rem; color: #344054; line-height: 1.45; }}

        .rec-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 0.75rem;
            margin-top: 0.45rem;
        }}
        .rec-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }}
        .rec-domain {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {OLIST_BLUE};
            margin-bottom: 0.25rem;
        }}
        .rec-finding {{ font-size: 0.79rem; color: {INK}; line-height: 1.42; margin-bottom: 0.4rem; }}
        .rec-action {{
            font-size: 0.76rem;
            color: {INK_SUB};
            line-height: 1.42;
            padding-top: 0.4rem;
            border-top: 1px solid #F0F2F5;
        }}
        .rec-kpi {{ font-size: 0.71rem; color: {MUTED}; margin-top: 0.35rem; }}

        .honest-note {{
            font-size: 0.73rem;
            line-height: 1.45;
            color: {MUTED};
            border-top: 1px solid #F0F2F5;
            padding-top: 0.65rem;
            margin-top: 0.75rem;
        }}

        /* Buttons & inputs */
        .stButton > button {{
            border-radius: 8px;
            border: 1px solid {BORDER};
            background: {SURFACE};
            color: {INK};
            font-size: 0.79rem;
            font-weight: 500;
            padding: 0.38rem 0.7rem;
            transition: border-color 0.12s ease, background 0.12s ease, color 0.12s ease;
        }}
        .stButton > button:hover {{ border-color: {OLIST_BLUE}; color: {OLIST_BLUE}; background: #F5F7FF; }}
        .stDownloadButton > button {{
            border-radius: 8px;
            border: 1px solid {OLIST_BLUE};
            background: {OLIST_BLUE};
            color: #FFFFFF;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .stDownloadButton > button:hover {{
            background: {OLIST_BLUE_DARK};
            border-color: {OLIST_BLUE_DARK};
            color: #FFFFFF;
        }}
        .stNumberInput label, .stSelectbox label, .stSlider label, .stRadio label {{
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            color: #344054 !important;
        }}
        </style>
        """
    )


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict[str, Any]:
    return load_model_bundle()


@st.cache_data(show_spinner=False)
def get_tables() -> dict[str, pd.DataFrame]:
    return load_analytics_tables()


@st.cache_data(show_spinner=False)
def get_reference() -> dict[str, Any]:
    return load_order_reference()


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _apply_order_to_state(
    order: dict[str, Any],
    kind: str,
    valid_categories: list[str],
    preset_key: str = "",
    row_num: int = 0,
) -> None:
    cat = str(order.get("main_category", "perfumery"))
    if cat not in valid_categories:
        cat = valid_categories[0]
    state = str(order.get("customer_state", "SP")).upper()
    if state not in STATE_NAMES:
        state = "SP"
    pay = str(order.get("payment_type_main", "credit_card")).lower()
    if pay not in PAYMENT_LABELS_I18N["en"]:
        pay = "credit_card"

    n_items = int(np.clip(round(float(order.get("n_items", 1))), 1, 20))
    n_cats = int(np.clip(round(float(order.get("n_distinct_categories", 1))), 1, n_items))
    total_price = float(np.clip(round(float(order.get("total_price", 89.90)), 2), 1.0, 15000.0))
    total_freight = float(np.clip(round(float(order.get("total_freight", 17.17)), 2), 0.0, 2000.0))
    pay_total = float(
        np.clip(round(float(order.get("payment_value_total", total_price + total_freight)), 2), 1.0, 20000.0)
    )

    st.session_state["active_order_id"] = str(order.get("order_id", "SIM-ORDER"))
    st.session_state["active_order_city"] = str(order.get("customer_city", STATE_NAMES[state])).title()
    st.session_state["active_source_kind"] = kind
    st.session_state["active_preset_key"] = preset_key
    st.session_state["active_row_num"] = row_num

    st.session_state["w_category"] = cat
    st.session_state["w_price"] = total_price
    st.session_state["w_freight"] = total_freight
    st.session_state["w_n_items"] = n_items
    st.session_state["w_n_cats"] = n_cats
    st.session_state["w_weight"] = int(np.clip(round(float(order.get("product_weight_g", 750))), 50, 40000))
    st.session_state["w_state"] = state
    st.session_state["w_distance"] = float(np.clip(round(float(order.get("distance_km", 210.0)), 1), 0.0, 5000.0))
    st.session_state["w_est_days"] = float(
        np.clip(round(float(order.get("estimated_delivery_days", 21.0)), 1), 1.0, 120.0)
    )
    st.session_state["w_deliv_days"] = float(
        np.clip(round(float(order.get("delivery_duration_days", 10.0)), 1), 0.5, 180.0)
    )
    st.session_state["w_payment"] = pay
    st.session_state["w_installments"] = int(np.clip(round(float(order.get("payment_installments_max", 1))), 1, 24))
    st.session_state["w_dow"] = int(np.clip(round(float(order.get("purchase_dayofweek", 2))), 0, 6))
    st.session_state["w_hour"] = int(np.clip(round(float(order.get("purchase_hour", 14))), 0, 23))
    st.session_state["w_review"] = int(np.clip(round(float(order.get("review_score", 5))), 1, 5))

    expected_sum = round(total_price + total_freight, 2)
    is_custom_pay = abs(pay_total - expected_sum) > 0.05
    st.session_state["w_use_custom_pay"] = is_custom_pay
    st.session_state["w_custom_pay_total"] = pay_total

    # Sync language-keyed selectbox widgets so ID <-> EN updates display text immediately
    _sync_localized_widgets(pay, st.session_state["w_dow"])


def _coerce_dow(val: Any) -> int:
    """Safely convert int, numeric string, or ID/EN day name to 0..6."""
    if isinstance(val, (int, np.integer)):
        return int(np.clip(int(val), 0, 6))
    text = str(val).strip()
    if text.isdigit():
        return int(np.clip(int(text), 0, 6))
    for names in DAY_NAMES_I18N.values():
        for idx, name in enumerate(names):
            if text.lower() == name.lower():
                return idx
    try:
        return int(np.clip(round(float(text)), 0, 6))
    except (TypeError, ValueError):
        return 2


def _coerce_payment(val: Any) -> str:
    """Safely convert canonical payment key or ID/EN label to canonical key."""
    text = str(val).strip().lower()
    if text in PAYMENT_LABELS_I18N["en"]:
        return text
    for labels in PAYMENT_LABELS_I18N.values():
        for key, label in labels.items():
            if text == label.strip().lower():
                return key
    return "credit_card"


def _sync_localized_widgets(pay_key: str, dow_idx: int) -> None:
    for code in ("id", "en"):
        st.session_state[f"ui_payment_str_{code}"] = PAYMENT_LABELS_I18N[code][pay_key]
        st.session_state[f"ui_dow_str_{code}"] = DAY_NAMES_I18N[code][dow_idx]


def init_state(valid_categories: list[str]) -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "id"
    if "w_category" not in st.session_state:
        first_name = "SP Perfumery · 5★"
        _apply_order_to_state(CURATED_PRESETS[first_name], "preset", valid_categories, preset_key=first_name)
    if "rand_idx" not in st.session_state:
        st.session_state["rand_idx"] = 0

    # Self-heal any stale session values (e.g. 'Monday' left behind from hot-reload)
    clean_pay = _coerce_payment(st.session_state.get("w_payment", "credit_card"))
    clean_dow = _coerce_dow(st.session_state.get("w_dow", 2))
    st.session_state["w_payment"] = clean_pay
    st.session_state["w_dow"] = clean_dow
    for code in ("id", "en"):
        valid_pay_labels = set(PAYMENT_LABELS_I18N[code].values())
        valid_day_names = set(DAY_NAMES_I18N[code])
        if st.session_state.get(f"ui_payment_str_{code}") not in valid_pay_labels:
            st.session_state[f"ui_payment_str_{code}"] = PAYMENT_LABELS_I18N[code][clean_pay]
        if st.session_state.get(f"ui_dow_str_{code}") not in valid_day_names:
            st.session_state[f"ui_dow_str_{code}"] = DAY_NAMES_I18N[code][clean_dow]


def load_preset_cb(preset_name: str, valid_categories: list[str]) -> None:
    _apply_order_to_state(CURATED_PRESETS[preset_name], "preset", valid_categories, preset_key=preset_name)


def load_random_order_cb(sample_pool: pd.DataFrame, valid_categories: list[str]) -> None:
    if sample_pool.empty:
        return
    idx = int(st.session_state.get("rand_idx", 0)) % len(sample_pool)
    row = sample_pool.iloc[idx].to_dict()
    st.session_state["rand_idx"] = idx + 1
    _apply_order_to_state(row, "dataset", valid_categories, row_num=idx + 1)


def sync_items_cats_cb() -> None:
    if st.session_state["w_n_cats"] > st.session_state["w_n_items"]:
        st.session_state["w_n_cats"] = st.session_state["w_n_items"]


def on_state_change_cb(state_stats: dict[str, Any]) -> None:
    st_code = st.session_state["w_state"]
    info = state_stats.get(st_code)
    if info:
        st.session_state["active_order_city"] = str(info.get("city", STATE_NAMES[st_code])).title()
    st.session_state["active_order_id"] = "CUSTOM-ORDER"
    st.session_state["active_source_kind"] = "custom"


def sync_payment_cb(widget_key: str) -> None:
    new_key = _coerce_payment(st.session_state[widget_key])
    if new_key != _coerce_payment(st.session_state.get("w_payment", "credit_card")):
        st.session_state["w_payment"] = new_key
        _sync_localized_widgets(new_key, _coerce_dow(st.session_state.get("w_dow", 2)))
        mark_custom_cb()


def sync_dow_cb(widget_key: str) -> None:
    new_dow = _coerce_dow(st.session_state[widget_key])
    if new_dow != _coerce_dow(st.session_state.get("w_dow", 2)):
        st.session_state["w_dow"] = new_dow
        _sync_localized_widgets(_coerce_payment(st.session_state.get("w_payment", "credit_card")), new_dow)
        mark_custom_cb()


def mark_custom_cb() -> None:
    st.session_state["active_order_id"] = "CUSTOM-ORDER"
    st.session_state["active_source_kind"] = "custom"


def active_preset_display(lang: str) -> str:
    kind = st.session_state.get("active_source_kind", "custom")
    if kind == "preset":
        return str(st.session_state.get("active_preset_key", "SP Perfumery · 5★"))
    if kind == "dataset":
        return tr(lang, "dataset_row_label", n=int(st.session_state.get("active_row_num", 1)))
    return tr(lang, "custom_sim_label")


def build_localized_action(
    lang: str,
    primary_score: float,
    primary_threshold: float,
    is_late: bool,
    delivery_delay: float,
    review_score: int,
) -> dict[str, str]:
    if is_late and review_score <= 2:
        return {
            "tone": "alert",
            "title": tr(lang, "act_alert_title"),
            "channel": tr(lang, "act_alert_channel"),
            "body": tr(lang, "act_alert_body", delay=delivery_delay, review=review_score),
        }
    if primary_score >= primary_threshold:
        return {
            "tone": "positive",
            "title": tr(lang, "act_pos_title"),
            "channel": tr(lang, "act_pos_channel"),
            "body": tr(lang, "act_pos_body", score=primary_score, thr=primary_threshold),
        }
    if is_late:
        return {
            "tone": "caution",
            "title": tr(lang, "act_caution_title"),
            "channel": tr(lang, "act_caution_channel"),
            "body": tr(lang, "act_caution_body", delay=delivery_delay),
        }
    return {
        "tone": "neutral",
        "title": tr(lang, "act_neutral_title"),
        "channel": tr(lang, "act_neutral_channel"),
        "body": tr(lang, "act_neutral_body", score=primary_score, thr=primary_threshold),
    }


# ---------------------------------------------------------------------------
# Reusable chart builders (Altair — clean editorial styling)
# ---------------------------------------------------------------------------
def build_model_comparison_chart(scores_df: pd.DataFrame, lang: str) -> alt.Chart:
    chart_df = scores_df.copy()
    chart_df["label_x"] = np.maximum(chart_df["score"], chart_df["threshold"]) + 0.025
    model_order = list(chart_df["model"])
    above_lbl = tr(lang, "cmp_above")
    below_lbl = tr(lang, "cmp_below")
    bars = (
        alt.Chart(chart_df)
        .mark_bar(height=20, cornerRadiusEnd=4)
        .encode(
            y=alt.Y(
                "model:N",
                sort=model_order,
                title=None,
                axis=alt.Axis(
                    labelFontSize=11.5,
                    labelLimit=180,
                    labelOverlap=False,
                    labelPadding=8,
                    domain=False,
                    ticks=False,
                ),
            ),
            x=alt.X(
                "score:Q",
                scale=alt.Scale(domain=[0, 1.05]),
                title=tr(lang, "cmp_xaxis"),
                axis=alt.Axis(
                    values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                    gridColor="#F0F2F5",
                    labelFontSize=11,
                    titleFontSize=11,
                    titleColor=MUTED,
                ),
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=[above_lbl, below_lbl], range=[OLIST_BLUE, "#98A2B3"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("model:N", title=tr(lang, "cmp_tt_model")),
                alt.Tooltip("score:Q", title=tr(lang, "cmp_tt_score"), format=".3f"),
                alt.Tooltip("threshold:Q", title=tr(lang, "cmp_tt_thr"), format=".3f"),
                alt.Tooltip("status:N", title=tr(lang, "cmp_tt_dec")),
            ],
        )
    )
    ticks = (
        alt.Chart(chart_df)
        .mark_tick(color=INK, thickness=2.2, size=24)
        .encode(
            y=alt.Y("model:N", sort=model_order),
            x="threshold:Q",
            tooltip=[
                alt.Tooltip("model:N", title=tr(lang, "cmp_tt_model")),
                alt.Tooltip("threshold:Q", title=tr(lang, "cmp_tt_thr"), format=".3f"),
            ],
        )
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", fontSize=11, fontWeight="bold", color=INK)
        .encode(
            y=alt.Y("model:N", sort=model_order),
            x=alt.X("label_x:Q"),
            text=alt.Text("label_text:N"),
        )
    )
    return (
        (bars + ticks + labels)
        .properties(height=max(145, 42 * len(chart_df) + 22))
        .configure_view(strokeWidth=0)
    )


def build_drivers_chart(contrib_df: pd.DataFrame, lang: str) -> alt.Chart:
    max_abs = max(float(contrib_df["contribution"].abs().max()), 0.15)
    pad = max_abs * 1.28
    up_lbl = tr(lang, "drv_up")
    down_lbl = tr(lang, "drv_down")
    base = alt.Chart(contrib_df)
    bars = base.mark_bar(height=16, cornerRadius=3).encode(
        y=alt.Y(
            "label:N",
            sort=list(contrib_df["label"]),
            title=None,
            axis=alt.Axis(
                labelFontSize=11,
                labelLimit=180,
                labelOverlap=False,
                labelPadding=8,
                domain=False,
                ticks=False,
            ),
        ),
        x=alt.X(
            "contribution:Q",
            scale=alt.Scale(domain=[-pad, pad]),
            title=tr(lang, "drv_xaxis"),
            axis=alt.Axis(gridColor="#F0F2F5", labelFontSize=10.5, titleFontSize=11, titleColor=MUTED),
        ),
        color=alt.Color(
            "direction:N",
            scale=alt.Scale(domain=[up_lbl, down_lbl], range=[GREEN, RED]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("label:N", title=tr(lang, "drv_tt_feat")),
            alt.Tooltip("raw_value:Q", title=tr(lang, "drv_tt_val"), format=".2f"),
            alt.Tooltip("contribution:Q", title=tr(lang, "drv_tt_shift"), format="+.3f"),
        ],
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#98A2B3", strokeDash=[3, 3]).encode(x="x:Q")
    return (bars + zero_rule).properties(height=max(200, 29 * len(contrib_df) + 20)).configure_view(strokeWidth=0)


# ---------------------------------------------------------------------------
# Header + compact ID / EN switcher
# ---------------------------------------------------------------------------
def render_header(kpis: dict[str, Any], tables: dict[str, pd.DataFrame], lang: str) -> None:
    orders_txt = f"{kpis['orders']:,}" if kpis else "96,478"
    cust_txt = f"{kpis['customers']:,}" if kpis else "93,358"
    gmv_txt = f"R$ {kpis['revenue_brl'] / 1e6:.2f}M" if kpis else "R$ 15.42M"
    base_rate = "3.36%"
    if "lift_table" in tables and not tables["lift_table"].empty:
        lt = tables["lift_table"]
        base_rate = f"{100.0 * lt['repeaters'].sum() / lt['customers'].sum():.2f}%"

    svg_mark = (
        f'<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="28" height="28" rx="7" fill="{OLIST_BLUE}"/>'
        f'<circle cx="14" cy="14" r="6" stroke="#FFFFFF" stroke-width="2.6"/>'
        f'<circle cx="20.6" cy="7.4" r="2" fill="#FFFFFF"/>'
        f'</svg>'
    )
    render_html(
        f"""
        <div class="olist-topbar">
          <div class="olist-brand">
            {svg_mark}
            <span class="olist-wordmark">olist</span>
            <span class="olist-divider"></span>
            <div>
              <div class="olist-subtitle">{html.escape(tr(lang, 'topbar_subtitle'))}</div>
              <div class="olist-subnote">{html.escape(tr(lang, 'topbar_subnote'))}</div>
            </div>
          </div>
          <div class="olist-meta-strip">
            <div class="olist-meta-item">
              <div class="olist-meta-val">{orders_txt}</div>
              <div class="olist-meta-lbl">{html.escape(tr(lang, 'meta_orders'))}</div>
            </div>
            <div class="olist-meta-item">
              <div class="olist-meta-val">{cust_txt}</div>
              <div class="olist-meta-lbl">{html.escape(tr(lang, 'meta_buyers'))}</div>
            </div>
            <div class="olist-meta-item">
              <div class="olist-meta-val">{gmv_txt}</div>
              <div class="olist-meta-lbl">{html.escape(tr(lang, 'meta_gmv'))}</div>
            </div>
            <div class="olist-meta-item">
              <div class="olist-meta-val">{base_rate}</div>
              <div class="olist-meta-lbl">{html.escape(tr(lang, 'meta_base_rate'))}</div>
            </div>
          </div>
        </div>
        """
    )


def render_language_bar() -> str:
    spacer, lang_col = st.columns([5.35, 0.95], gap="small")
    with spacer:
        st.empty()
    with lang_col:
        chosen = st.segmented_control(
            "Language",
            options=["id", "en"],
            format_func=lambda code: LANG_OPTIONS[code],
            default=st.session_state.get("lang", "id"),
            label_visibility="collapsed",
            key="lang_ctrl",
        )
    lang = chosen if chosen in ("id", "en") else st.session_state.get("lang", "id")
    st.session_state["lang"] = lang
    return lang


# ---------------------------------------------------------------------------
# Tab 1: Order Simulator
# ---------------------------------------------------------------------------
def render_simulator_tab(
    bundle: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    ref: dict[str, Any],
    lang: str,
) -> None:
    categories: list[str] = ref["categories"]
    state_stats: dict[str, Any] = ref["state_stats"]
    cat_stats: dict[str, Any] = ref["category_stats"]
    sample_pool: pd.DataFrame = ref["sample_pool"]
    pay_labels = PAYMENT_LABELS_I18N[lang]
    day_names = DAY_NAMES_I18N[lang]
    preset_subs = PRESET_SUBTITLES_I18N[lang]
    model_descs = MODEL_SHORT_DESC_I18N[lang]

    render_html(
        f"""
        <div class="guide-steps">
          <div class="guide-step">
            <span class="guide-step-num">1</span>
            <div>
              <div class="guide-step-title">{tr(lang, 'step1_title')}</div>
              <div class="guide-step-desc">{tr(lang, 'step1_desc')}</div>
            </div>
          </div>
          <div class="guide-step">
            <span class="guide-step-num">2</span>
            <div>
              <div class="guide-step-title">{tr(lang, 'step2_title')}</div>
              <div class="guide-step-desc">{tr(lang, 'step2_desc')}</div>
            </div>
          </div>
          <div class="guide-step">
            <span class="guide-step-num">3</span>
            <div>
              <div class="guide-step-title">{tr(lang, 'step3_title')}</div>
              <div class="guide-step-desc">{tr(lang, 'step3_desc')}</div>
            </div>
          </div>
        </div>
        <div class="preset-caption">{tr(lang, 'preset_caption')}</div>
        """
    )

    pcols = st.columns([1.05, 1.05, 1.05, 1.05, 1.05, 1.25], gap="small")
    for idx, pname in enumerate(CURATED_PRESETS.keys()):
        with pcols[idx]:
            st.button(
                pname,
                key=f"preset_{idx}",
                width="stretch",
                on_click=load_preset_cb,
                args=(pname, categories),
                help=preset_subs[pname],
            )
    with pcols[4]:
        st.button(
            tr(lang, "btn_random_order"),
            key="preset_random",
            width="stretch",
            disabled=sample_pool.empty,
            on_click=load_random_order_cb,
            args=(sample_pool, categories),
            help=tr(lang, "btn_random_help"),
        )
    with pcols[5]:
        active_lbl = html.escape(active_preset_display(lang))
        render_html(
            f'<div style="text-align:right; padding-top:0.42rem; font-size:0.75rem; color:{MUTED};">'
            f'{html.escape(tr(lang, "preset_loaded"))} <strong style="color:{INK};">{active_lbl}</strong></div>'
        )

    left_col, right_col = st.columns([1.3, 1.0], gap="large")

    # -------- Left: Marketplace Checkout Builder --------
    with left_col:
        # 01 Basket & Product
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-num">01</span><span class="sec-title">{tr(lang, "s1_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "s1_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "s1_guide")}</div>'
            )
            c1, c2 = st.columns([1.35, 1.0])
            with c1:
                st.selectbox(
                    tr(lang, "lbl_category"),
                    options=categories,
                    format_func=format_category,
                    key="w_category",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_category"),
                )
            with c2:
                st.number_input(
                    tr(lang, "lbl_weight"),
                    min_value=50,
                    max_value=40000,
                    step=50,
                    key="w_weight",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_weight"),
                )

            c3, c4 = st.columns(2)
            with c3:
                st.number_input(
                    tr(lang, "lbl_subtotal"),
                    min_value=1.0,
                    max_value=15000.0,
                    step=5.0,
                    format="%.2f",
                    key="w_price",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_subtotal"),
                )
            with c4:
                st.number_input(
                    tr(lang, "lbl_freight"),
                    min_value=0.0,
                    max_value=2000.0,
                    step=1.0,
                    format="%.2f",
                    key="w_freight",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_freight"),
                )

            c5, c6 = st.columns(2)
            with c5:
                st.number_input(
                    tr(lang, "lbl_n_items"),
                    min_value=1,
                    max_value=20,
                    step=1,
                    key="w_n_items",
                    on_change=lambda: (sync_items_cats_cb(), mark_custom_cb()),
                    help=tr(lang, "help_n_items"),
                )
            with c6:
                st.number_input(
                    tr(lang, "lbl_n_cats"),
                    min_value=1,
                    max_value=int(st.session_state["w_n_items"]),
                    step=1,
                    key="w_n_cats",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_n_cats"),
                )

            subtotal_v = float(st.session_state["w_price"])
            freight_v = float(st.session_state["w_freight"])
            fr_ratio = freight_v / max(subtotal_v, 0.01)
            cat_info = cat_stats.get(st.session_state["w_category"])
            cat_bench = (
                tr(lang, "cat_median_fmt", price=format_brl(cat_info["med_price"]), weight=int(cat_info["med_weight"]))
                if cat_info
                else tr(lang, "cat_median_fallback")
            )
            pay_display = (
                float(st.session_state["w_custom_pay_total"])
                if st.session_state.get("w_use_custom_pay", False)
                else subtotal_v + freight_v
            )
            fr_pct_txt = tr(lang, "kv_freight_pct", pct=fr_ratio * 100.0)
            render_html(
                f"""
                <div class="inline-summary">
                  <div>
                    <div class="inline-kv-lbl">{tr(lang, 'kv_order_total')}</div>
                    <div class="inline-kv-val">{format_brl(pay_display)}</div>
                  </div>
                  <div>
                    <div class="inline-kv-lbl">{tr(lang, 'kv_freight_ratio')}</div>
                    <div class="inline-kv-val">{fr_ratio:.2f} ({fr_pct_txt})</div>
                  </div>
                  <div style="margin-left:auto; align-self:center; font-size:0.74rem; color:{MUTED};">
                    {html.escape(cat_bench)}
                  </div>
                </div>
                """
            )

        # 02 Shipping & Fulfillment
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-num">02</span><span class="sec-title">{tr(lang, "s2_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "s2_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "s2_guide")}</div>'
            )
            s1, s2 = st.columns([1.3, 1.0])
            with s1:
                st.selectbox(
                    tr(lang, "lbl_state"),
                    options=sorted(STATE_NAMES.keys()),
                    format_func=lambda code: f"{code} — {STATE_NAMES[code]}",
                    key="w_state",
                    on_change=on_state_change_cb,
                    args=(state_stats,),
                    help=tr(lang, "help_state"),
                )
            with s2:
                st.number_input(
                    tr(lang, "lbl_distance"),
                    min_value=0.0,
                    max_value=5000.0,
                    step=25.0,
                    format="%.1f",
                    key="w_distance",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_distance"),
                )

            d1, d2 = st.columns(2)
            with d1:
                st.slider(
                    tr(lang, "lbl_est_days"),
                    min_value=1.0,
                    max_value=60.0,
                    step=0.5,
                    format="%.1f",
                    key="w_est_days",
                    on_change=mark_custom_cb,
                )
            with d2:
                st.slider(
                    tr(lang, "lbl_deliv_days"),
                    min_value=0.5,
                    max_value=60.0,
                    step=0.5,
                    format="%.1f",
                    key="w_deliv_days",
                    on_change=mark_custom_cb,
                )

            delay_v = float(st.session_state["w_deliv_days"]) - float(st.session_state["w_est_days"])
            if delay_v <= -1.0:
                strip_cls, status_msg = "ship-strip-green", tr(lang, "ship_early", days=abs(delay_v))
            elif delay_v <= 0:
                strip_cls, status_msg = "ship-strip-amber", tr(lang, "ship_ontime")
            else:
                strip_cls, status_msg = "ship-strip-red", tr(lang, "ship_late", days=delay_v)

            st_info = state_stats.get(st.session_state["w_state"])
            st_hist = (
                tr(
                    lang,
                    "state_hist_fmt",
                    state=st.session_state["w_state"],
                    deliv=st_info["med_deliv"],
                    dist=st_info["med_dist"],
                    late=st_info["late_pct"],
                )
                if st_info
                else ""
            )
            render_html(
                f"""
                <div class="ship-strip {strip_cls}">
                  <strong>{html.escape(status_msg)}</strong>
                  <span style="opacity:0.85; font-size:0.74rem; font-variant-numeric:tabular-nums;">{html.escape(st_hist)}</span>
                </div>
                """
            )

        # 03 Payment & Customer Review
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-num">03</span><span class="sec-title">{tr(lang, "s3_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "s3_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "s3_guide")}</div>'
            )
            p1, p2 = st.columns([1.3, 1.0])
            pay_ui_key = f"ui_payment_str_{lang}"
            with p1:
                st.selectbox(
                    tr(lang, "lbl_payment"),
                    options=list(pay_labels.values()),
                    key=pay_ui_key,
                    on_change=sync_payment_cb,
                    args=(pay_ui_key,),
                    help=tr(lang, "help_payment"),
                )
            with p2:
                st.number_input(
                    tr(lang, "lbl_installments"),
                    min_value=1,
                    max_value=24,
                    step=1,
                    key="w_installments",
                    on_change=mark_custom_cb,
                    help=tr(lang, "help_installments"),
                )
            p3, p4 = st.columns([1.3, 1.0])
            dow_ui_key = f"ui_dow_str_{lang}"
            with p3:
                st.selectbox(
                    tr(lang, "lbl_dow"),
                    options=day_names,
                    key=dow_ui_key,
                    on_change=sync_dow_cb,
                    args=(dow_ui_key,),
                )
            with p4:
                st.number_input(
                    tr(lang, "lbl_hour"),
                    min_value=0,
                    max_value=23,
                    step=1,
                    key="w_hour",
                    on_change=mark_custom_cb,
                )

            st.radio(
                tr(lang, "lbl_review"),
                options=[1, 2, 3, 4, 5],
                format_func=lambda s: f"{s} {'★' * s}",
                horizontal=True,
                key="w_review",
                on_change=mark_custom_cb,
            )

            with st.expander(tr(lang, "exp_adv_pay")):
                st.caption(tr(lang, "exp_adv_pay_cap"))
                st.checkbox(tr(lang, "chk_adv_pay"), key="w_use_custom_pay", on_change=mark_custom_cb)
                st.number_input(
                    tr(lang, "lbl_custom_pay"),
                    min_value=1.0,
                    max_value=20000.0,
                    step=5.0,
                    format="%.2f",
                    disabled=not st.session_state["w_use_custom_pay"],
                    key="w_custom_pay_total",
                    on_change=mark_custom_cb,
                )

        # Cross-Sell Widget
        with st.container(border=True):
            cat_slug = st.session_state["w_category"]
            cat_pretty = format_category(cat_slug)
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{tr(lang, "xsell_title")}</span></div>'
                f'<span class="sec-hint">{html.escape(tr(lang, "xsell_hint", cat=cat_pretty))}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "xsell_guide")}</div>'
            )
            matched_rules = get_cross_sell_rules(cat_slug, tables.get("association_rules"), limit=3)
            if not matched_rules.empty:
                cards_html = []
                for _, rule in matched_rules.iterrows():
                    cons = html.escape(format_category(str(rule["consequent"])))
                    stats_html = tr(
                        lang,
                        "xsell_stats",
                        conf=float(rule["confidence"]) * 100.0,
                        lift=float(rule["lift"]),
                        supp=float(rule["support"]) * 100.0,
                    )
                    cards_html.append(
                        f'<div class="xsell-card">'
                        f'<div class="xsell-cat">+ {cons}</div>'
                        f'<div class="xsell-stats">{stats_html}</div>'
                        f'</div>'
                    )
                render_html(f'<div class="xsell-grid">{"".join(cards_html)}</div>')
            else:
                st.caption(tr(lang, "xsell_empty", cat=cat_pretty))

    # -------- Assemble order & run live predictions --------
    subtotal_val = float(st.session_state["w_price"])
    freight_val = float(st.session_state["w_freight"])
    payment_total_val = (
        float(st.session_state["w_custom_pay_total"])
        if st.session_state["w_use_custom_pay"]
        else subtotal_val + freight_val
    )
    order_dict = {
        "order_id": st.session_state.get("active_order_id", "CUSTOM-ORDER"),
        "customer_state": st.session_state["w_state"],
        "main_category": st.session_state["w_category"],
        "payment_type_main": _coerce_payment(st.session_state["w_payment"]),
        "payment_installments_max": int(st.session_state["w_installments"]),
        "total_price": subtotal_val,
        "total_freight": freight_val,
        "payment_value_total": payment_total_val,
        "n_items": int(st.session_state["w_n_items"]),
        "n_distinct_categories": int(st.session_state["w_n_cats"]),
        "delivery_duration_days": float(st.session_state["w_deliv_days"]),
        "estimated_delivery_days": float(st.session_state["w_est_days"]),
        "review_score": int(st.session_state["w_review"]),
        "distance_km": float(st.session_state["w_distance"]),
        "product_weight_g": float(st.session_state["w_weight"]),
        "purchase_dayofweek": _coerce_dow(st.session_state["w_dow"]),
        "purchase_hour": int(st.session_state["w_hour"]),
    }
    derived = compute_derived_fields(order_dict)
    X_row = build_feature_row(order_dict, bundle["features"])
    preds = predict_all_models(X_row, bundle)
    thresholds = bundle["thresholds"]

    # -------- Right: Order Receipt & Retention Propensity Card --------
    with right_col:
        with st.container(border=True):
            oid = html.escape(order_dict["order_id"][:14])
            city = html.escape(st.session_state.get("active_order_city", STATE_NAMES[order_dict["customer_state"]]))
            state_code = html.escape(order_dict["customer_state"])
            pay_short = html.escape(pay_labels[order_dict["payment_type_main"]])
            inst = order_dict["payment_installments_max"]
            deliv_badge = (
                f'<span class="pill pill-red">{html.escape(tr(lang, "badge_late", days=derived["delivery_delay_days"]))}</span>'
                if derived["is_late_delivery"] > 0
                else f'<span class="pill pill-green">{html.escape(tr(lang, "badge_ontime", days=order_dict["delivery_duration_days"]))}</span>'
            )
            items_txt = html.escape(tr(lang, "receipt_items_fmt", n=order_dict["n_items"]))
            ord_prefix = html.escape(tr(lang, "receipt_order_prefix"))

            render_html(
                f"""
                <div class="receipt-top">
                  <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                    <div>
                      <div class="receipt-id">{ord_prefix} #{oid} · {city}, {state_code}</div>
                      <div class="receipt-price">{format_brl(payment_total_val)}</div>
                      <div style="font-size:0.75rem; color:{INK_SUB}; margin-top:2px;">
                        {pay_short} · {inst}× · {items_txt} · {order_dict['review_score']}★
                      </div>
                    </div>
                    <div>{deliv_badge}</div>
                  </div>
                </div>
                """
            )

            available_models = list(preds.keys())
            default_idx = available_models.index("Logistic Regression") if "Logistic Regression" in available_models else 0
            primary_model = st.selectbox(
                tr(lang, "lbl_primary_model"),
                options=available_models,
                index=default_idx,
                help=tr(lang, "help_primary_model"),
            )
            primary_score = float(preds[primary_model][0])
            primary_thr = float(thresholds.get(primary_model, 0.5))
            is_flagged = primary_score >= primary_thr
            flag_pill = (
                f'<span class="pill pill-blue">{html.escape(tr(lang, "flag_above"))}</span>'
                if is_flagged
                else f'<span class="pill pill-neutral">{html.escape(tr(lang, "flag_below"))}</span>'
            )

            render_html(
                f"""
                <div class="score-label">{html.escape(tr(lang, 'score_label'))}</div>
                <div class="score-hero">
                  <div class="score-num">{primary_score:.3f}</div>
                  <div style="padding-bottom:0.2rem;">{flag_pill}</div>
                </div>
                <div style="font-size:0.74rem; color:{MUTED}; margin-top:-0.45rem; margin-bottom:0.35rem;">
                  {html.escape(model_descs.get(primary_model, ""))}
                </div>
                <div style="font-size:0.725rem; color:{INK_SUB}; line-height:1.42; margin-bottom:0.35rem;">
                  {tr(lang, 'score_explainer')}
                </div>
                """
            )

            lift_df = tables.get("lift_table")
            lr_score_for_decile = float(preds.get("Logistic Regression", np.array([primary_score]))[0])
            dec = estimate_decile(lr_score_for_decile, lift_df)
            dec_val = f"D{dec['decile']} / 10" if dec else "—"
            dec_sub = (
                tr(lang, "cell_decile_lr", score=lr_score_for_decile)
                if (dec and primary_model != "Logistic Regression")
                else (tr(lang, "cell_decile_mean", mean=dec["mean_probability"]) if dec else "")
            )
            lift_val = f"{dec['lift']:.2f}×" if dec else "—"
            lift_sub = tr(lang, "cell_lift_sub", rate=dec["repeat_rate_pct"]) if dec else ""
            margin_txt = tr(lang, "cell_cutoff_sub", margin=primary_score - primary_thr)

            render_html(
                f"""
                <div class="receipt-grid">
                  <div class="receipt-cell">
                    <div class="receipt-cell-lbl">{html.escape(tr(lang, 'cell_cutoff'))}</div>
                    <div class="receipt-cell-val">{primary_thr:.3f}</div>
                    <div class="receipt-cell-sub">{html.escape(margin_txt)}</div>
                  </div>
                  <div class="receipt-cell">
                    <div class="receipt-cell-lbl">{html.escape(tr(lang, 'cell_decile'))}</div>
                    <div class="receipt-cell-val">{dec_val}</div>
                    <div class="receipt-cell-sub">{html.escape(dec_sub)}</div>
                  </div>
                  <div class="receipt-cell">
                    <div class="receipt-cell-lbl">{html.escape(tr(lang, 'cell_lift'))}</div>
                    <div class="receipt-cell-val">{lift_val}</div>
                    <div class="receipt-cell-sub">{html.escape(lift_sub)}</div>
                  </div>
                </div>
                <div class="receipt-legend">{tr(lang, 'receipt_legend')}</div>
                """
            )

            act = build_localized_action(
                lang=lang,
                primary_score=primary_score,
                primary_threshold=primary_thr,
                is_late=bool(derived["is_late_delivery"] > 0),
                delivery_delay=float(derived["delivery_delay_days"]),
                review_score=int(order_dict["review_score"]),
            )
            st.markdown(
                f'<div style="font-size:0.74rem; color:{MUTED}; margin:0.1rem 0 0.15rem 0;">'
                f'{tr(lang, "action_intro")}</div>',
                unsafe_allow_html=True,
            )
            render_html(
                f"""
                <div class="action-box action-{act['tone']}">
                  <div class="action-head">
                    <span class="action-title">{html.escape(act['title'])}</span>
                    <span class="action-channel">{html.escape(act['channel'])}</span>
                  </div>
                  <div class="action-body">{html.escape(act['body'])}</div>
                </div>
                """
            )

            comp_rows = []
            for mname, probs in preds.items():
                sc = float(probs[0])
                thr = float(thresholds.get(mname, 0.5))
                comp_rows.append(
                    {
                        "model": mname,
                        "score": sc,
                        "threshold": thr,
                        "status": tr(lang, "cmp_above") if sc >= thr else tr(lang, "cmp_below"),
                        "label_text": f"{sc:.3f} · thr {thr:.2f}",
                    }
                )
            st.markdown(
                f'<div style="font-size:0.78rem; font-weight:600; color:{INK}; margin:0.4rem 0 0.1rem 0;">'
                f'{html.escape(tr(lang, "cmp_title"))}</div>'
                f'<div style="font-size:0.72rem; color:{INK_SUB}; line-height:1.4; margin-bottom:0.25rem;">'
                f'{tr(lang, "cmp_desc")}</div>',
                unsafe_allow_html=True,
            )
            st.altair_chart(build_model_comparison_chart(pd.DataFrame(comp_rows), lang), width="stretch")

            if bundle["ann_status"] == "tensorflow_missing":
                st.caption(tr(lang, "ann_missing_cap"))

            lr_pipe = bundle["models"].get("Logistic Regression")
            if lr_pipe is not None:
                contrib_df, intercept, total_logit = explain_lr_contributions(
                    X_row, lr_pipe, bundle["features"], top_k=8
                )
                contrib_df = contrib_df.copy()
                contrib_df["label"] = contrib_df["feature"].map(lambda col: human_feature_name_i18n(col, lang))
                contrib_df["direction"] = np.where(
                    contrib_df["contribution"] >= 0, tr(lang, "drv_up"), tr(lang, "drv_down")
                )
                drv_desc_html = tr(lang, "drv_desc", green=GREEN, red=RED)
                st.markdown(
                    f'<div style="font-size:0.78rem; font-weight:600; color:{INK}; margin:0.35rem 0 0.1rem 0;">'
                    f'{html.escape(tr(lang, "drv_title"))}</div>'
                    f'<div style="font-size:0.72rem; color:{INK_SUB}; line-height:1.4; margin-bottom:0.2rem;">'
                    f'{drv_desc_html}</div>',
                    unsafe_allow_html=True,
                )
                st.altair_chart(build_drivers_chart(contrib_df, lang), width="stretch")
                st.caption(
                    tr(
                        lang,
                        "drv_caption",
                        total=total_logit,
                        intercept=intercept,
                        prob=1.0 / (1.0 + np.exp(-total_logit)),
                    )
                )

            render_html(f'<div class="honest-note">{tr(lang, "honest_note")}</div>')


# ---------------------------------------------------------------------------
# Tab 2: Batch CSV Tester
# ---------------------------------------------------------------------------
def render_batch_tab(bundle: dict[str, Any], ref: dict[str, Any], lang: str) -> None:
    sample_pool: pd.DataFrame = ref["sample_pool"]

    render_html(f'<div class="guide-note">{tr(lang, "batch_guide")}</div>')

    with st.container(border=True):
        render_html(
            f'<div class="sec-head">'
            f'<div><span class="sec-title">{tr(lang, "batch_title")}</span></div>'
            f'<span class="sec-hint">{tr(lang, "batch_hint")}</span>'
            f'</div>'
            f'<div class="sec-guide">{tr(lang, "batch_sec_guide")}</div>'
        )
        uploaded = st.file_uploader(
            tr(lang, "batch_upload_lbl"),
            type=["csv"],
            help=tr(lang, "batch_upload_help", cols=", ".join(BATCH_TEMPLATE_COLS)),
        )
        b_act1, b_act2, b_spacer = st.columns([1.15, 1.15, 1.7], gap="small")
        with b_act1:
            use_demo = st.button(
                tr(lang, "batch_btn_demo"),
                width="stretch",
                disabled=sample_pool.empty,
            )
        with b_act2:
            template_df = pd.DataFrame(
                [
                    {**{"order_id": v["order_id"]}, **{k: v[k] for k in BATCH_TEMPLATE_COLS if k != "order_id"}}
                    for v in CURATED_PRESETS.values()
                ]
            )
            st.download_button(
                tr(lang, "batch_btn_tpl"),
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="olist_batch_template.csv",
                mime="text/csv",
                width="stretch",
            )

        if use_demo and not sample_pool.empty:
            st.session_state["batch_demo_df"] = sample_pool.head(25)[BATCH_TEMPLATE_COLS].copy()
        if uploaded is not None:
            st.session_state.pop("batch_demo_df", None)

    raw_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            source_label = uploaded.name if len(uploaded.name) <= 28 else uploaded.name[:25] + "..."
        except Exception as exc:
            st.error(tr(lang, "batch_err_read", err=exc))
            return
    elif "batch_demo_df" in st.session_state:
        raw_df = st.session_state["batch_demo_df"]
        source_label = tr(lang, "batch_src_demo")

    if raw_df is None or raw_df.empty:
        st.info(tr(lang, "batch_empty"))
        return

    X_batch, enriched = build_feature_frame(raw_df, bundle["features"])
    preds = predict_all_models(X_batch, bundle)
    thresholds = bundle["thresholds"]

    out_df = pd.DataFrame()
    if "order_id" in raw_df.columns:
        out_df["order_id"] = raw_df["order_id"].astype(str)
    else:
        out_df["order_id"] = [f"ROW-{i + 1:04d}" for i in range(len(raw_df))]

    for opt_col in ["customer_state", "main_category", "payment_type_main"]:
        if opt_col in raw_df.columns:
            out_df[opt_col] = raw_df[opt_col].astype(str)
    if "payment_value_total" in enriched.columns:
        out_df["order_brl"] = enriched["payment_value_total"].round(2)
    if "delivery_delay_days" in enriched.columns:
        out_df["delay_days"] = enriched["delivery_delay_days"].round(1)
    if "review_score" in raw_df.columns:
        out_df["review"] = pd.to_numeric(raw_df["review_score"], errors="coerce")

    for mname, probs in preds.items():
        short_col = mname.lower().replace(" ", "_").replace("(", "").replace(")", "") + "_score"
        out_df[short_col] = np.round(probs, 4)

    lr_col = "logistic_regression_score"
    lr_thr = float(thresholds.get("Logistic Regression", 0.578))
    if lr_col in out_df.columns:
        out_df["flag_lr_tuned"] = out_df[lr_col] >= lr_thr

    n_rows = len(out_df)
    n_flagged = int(out_df["flag_lr_tuned"].sum()) if "flag_lr_tuned" in out_df.columns else 0
    mean_lr = float(out_df[lr_col].mean()) if lr_col in out_df.columns else 0.0
    n_late = int((enriched["is_late_delivery"] > 0).sum()) if "is_late_delivery" in enriched.columns else 0

    render_html(
        f"""
        <div class="kpi-row">
          <div class="kpi-card">
            <div class="kpi-lbl">{html.escape(tr(lang, 'bkpi_scored'))}</div>
            <div class="kpi-val">{n_rows:,}</div>
            <div class="kpi-sub">{html.escape(source_label)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">{html.escape(tr(lang, 'bkpi_flagged'))}</div>
            <div class="kpi-val">{n_flagged:,}</div>
            <div class="kpi-sub">{html.escape(tr(lang, 'bkpi_flagged_sub', pct=100.0 * n_flagged / max(n_rows, 1), thr=lr_thr))}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">{html.escape(tr(lang, 'bkpi_mean'))}</div>
            <div class="kpi-val">{mean_lr:.3f}</div>
            <div class="kpi-sub">{html.escape(tr(lang, 'bkpi_mean_sub'))}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">{html.escape(tr(lang, 'bkpi_late'))}</div>
            <div class="kpi-val">{n_late:,}</div>
            <div class="kpi-sub">{html.escape(tr(lang, 'bkpi_late_sub', pct=100.0 * n_late / max(n_rows, 1)))}</div>
          </div>
        </div>
        """
    )

    with st.container(border=True):
        st.caption(tr(lang, "batch_tbl_cap"))
        only_flagged = st.checkbox(tr(lang, "batch_only_flagged"), value=False)
        view_df = out_df[out_df["flag_lr_tuned"]] if (only_flagged and "flag_lr_tuned" in out_df.columns) else out_df
        if lr_col in view_df.columns:
            view_df = view_df.sort_values(lr_col, ascending=False)

        display_df = view_df.copy()
        display_df["order_id"] = display_df["order_id"].astype(str).str.slice(0, 10)
        if "main_category" in display_df.columns:
            display_df["main_category"] = display_df["main_category"].map(format_category)
        if "payment_type_main" in display_df.columns:
            short_pay = SHORT_PAY_I18N[lang]
            display_df["payment_type_main"] = display_df["payment_type_main"].map(
                lambda x: short_pay.get(str(x).lower(), str(x))
            )

        col_cfg: dict[str, Any] = {
            "order_id": st.column_config.TextColumn(tr(lang, "col_order_id"), width="small"),
            "customer_state": st.column_config.TextColumn(tr(lang, "col_state"), width="small"),
            "main_category": st.column_config.TextColumn(tr(lang, "col_category"), width="medium"),
            "payment_type_main": st.column_config.TextColumn(tr(lang, "col_pay"), width="small"),
            "order_brl": st.column_config.NumberColumn(tr(lang, "col_total"), format="R$ %.2f", width="small"),
            "delay_days": st.column_config.NumberColumn(tr(lang, "col_delay"), format="%+.1f", width="small"),
            "review": st.column_config.NumberColumn(tr(lang, "col_rate"), format="%d★", width="small"),
            "flag_lr_tuned": st.column_config.CheckboxColumn(tr(lang, "col_flag"), width="small"),
        }
        short_names = {
            "Logistic Regression": "LR",
            "Hist Gradient Boosting": "HistGB",
            "Random Forest": "RF",
            "ANN (MLP)": "ANN",
        }
        for mname in preds.keys():
            short_col = mname.lower().replace(" ", "_").replace("(", "").replace(")", "") + "_score"
            col_cfg[short_col] = st.column_config.ProgressColumn(
                short_names.get(mname, mname),
                format="%.3f",
                min_value=0.0,
                max_value=1.0,
                width="small",
            )

        st.dataframe(display_df.reset_index(drop=True), column_config=col_cfg, width="stretch", hide_index=True)

        st.download_button(
            tr(lang, "batch_btn_dl"),
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="olist_scored_orders.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Tab 3: Analytics & Models
# ---------------------------------------------------------------------------
def render_analytics_tab(
    bundle: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    ref: dict[str, Any],
    lang: str,
) -> None:
    render_html(f'<div class="guide-note">{tr(lang, "ana_guide")}</div>')

    kpis = ref["kpis"]
    if kpis:
        render_html(
            f"""
            <div class="kpi-row">
              <div class="kpi-card">
                <div class="kpi-lbl">{html.escape(tr(lang, 'akpi_aov'))}</div>
                <div class="kpi-val">{format_brl(kpis['aov_brl'])}</div>
                <div class="kpi-sub">{html.escape(tr(lang, 'akpi_aov_sub', n=kpis['orders']))}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">{html.escape(tr(lang, 'akpi_repeat'))}</div>
                <div class="kpi-val">{kpis['repeat_rate_pct']:.2f}%</div>
                <div class="kpi-sub">{html.escape(tr(lang, 'akpi_repeat_sub'))}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">{html.escape(tr(lang, 'akpi_late'))}</div>
                <div class="kpi-val">{kpis['late_rate_pct']:.1f}%</div>
                <div class="kpi-sub">{html.escape(tr(lang, 'akpi_late_sub', d=kpis['avg_delivery_days']))}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">{html.escape(tr(lang, 'akpi_rev'))}</div>
                <div class="kpi-val">{kpis['avg_review']:.2f} / 5</div>
                <div class="kpi-sub">{html.escape(tr(lang, 'akpi_rev_sub'))}</div>
              </div>
            </div>
            """
        )

    c_left, c_right = st.columns([1.0, 1.0], gap="large")
    with c_left:
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{tr(lang, "bm_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "bm_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "bm_guide")}</div>'
            )
            mc = tables.get("model_comparison")
            if mc is not None and not mc.empty:
                model_order = list(mc["model"])
                melt = mc.melt(id_vars=["model"], value_vars=["roc_auc", "pr_auc"], var_name="metric", value_name="value")
                melt["metric"] = melt["metric"].map({"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"})
                chart = (
                    alt.Chart(melt)
                    .mark_bar(cornerRadiusEnd=3)
                    .encode(
                        y=alt.Y(
                            "model:N",
                            sort=model_order,
                            title=None,
                            axis=alt.Axis(labelFontSize=11, labelLimit=170, labelOverlap=False, labelPadding=8, domain=False, ticks=False),
                        ),
                        yOffset="metric:N",
                        x=alt.X("value:Q", title=tr(lang, "bm_xaxis"), scale=alt.Scale(domain=[0, 0.65]), axis=alt.Axis(gridColor="#F0F2F5", labelFontSize=11)),
                        color=alt.Color(
                            "metric:N",
                            scale=alt.Scale(domain=["ROC-AUC", "PR-AUC"], range=[OLIST_BLUE, "#64748B"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["model:N", "metric:N", alt.Tooltip("value:Q", format=".4f")],
                    )
                    .properties(height=245)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart, width="stretch")

    with c_right:
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{tr(lang, "lift_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "lift_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "lift_guide")}</div>'
            )
            lt = tables.get("lift_table")
            if lt is not None and not lt.empty:
                bars = (
                    alt.Chart(lt)
                    .mark_bar(color=OLIST_BLUE, opacity=0.88, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("decile:O", title=tr(lang, "lift_xaxis"), axis=alt.Axis(labelAngle=0, labelOverlap=False, domain=False, ticks=False)),
                        y=alt.Y("lift:Q", title=tr(lang, "lift_yaxis"), axis=alt.Axis(gridColor="#F0F2F5")),
                        tooltip=[
                            alt.Tooltip("decile:O", title=tr(lang, "col_decile")),
                            alt.Tooltip("lift:Q", title=tr(lang, "col_lift"), format=".2f"),
                            alt.Tooltip("repeat_rate_pct:Q", title=tr(lang, "col_repeat_pct"), format=".2f"),
                            alt.Tooltip("cumulative_capture_pct:Q", title=tr(lang, "col_capture"), format=".1f"),
                        ],
                    )
                )
                base_line = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=RED, strokeDash=[4, 3]).encode(y="y:Q")
                st.altair_chart((bars + base_line).properties(height=245).configure_view(strokeWidth=0), width="stretch")

    mc = tables.get("model_comparison")
    lt = tables.get("lift_table")
    with st.expander(tr(lang, "ana_exp_tables"), expanded=True):
        if mc is not None and not mc.empty:
            st.markdown(
                f'<div style="font-size:0.78rem; font-weight:600; color:{INK}; margin-bottom:0.25rem;">'
                f'{html.escape(tr(lang, "tbl_bm_title"))}</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                mc.rename(
                    columns={
                        "model": tr(lang, "col_model"),
                        "threshold": tr(lang, "col_cutoff"),
                        "accuracy": tr(lang, "col_accuracy"),
                        "precision": tr(lang, "col_precision"),
                        "recall": tr(lang, "col_recall"),
                        "f1": "F1",
                        "roc_auc": "ROC-AUC",
                        "pr_auc": "PR-AUC",
                    }
                ).round(4),
                width="stretch",
                hide_index=True,
            )
        if lt is not None and not lt.empty:
            st.markdown(
                f'<div style="font-size:0.78rem; font-weight:600; color:{INK}; margin:0.55rem 0 0.25rem 0;">'
                f'{html.escape(tr(lang, "tbl_lift_title"))}</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                lt[["decile", "customers", "repeaters", "mean_probability", "repeat_rate_pct", "lift", "cumulative_capture_pct"]]
                .rename(
                    columns={
                        "decile": tr(lang, "col_decile"),
                        "customers": tr(lang, "col_customers"),
                        "repeaters": tr(lang, "col_repeaters"),
                        "mean_probability": tr(lang, "col_mean_score"),
                        "repeat_rate_pct": tr(lang, "col_repeat_pct"),
                        "lift": tr(lang, "col_lift"),
                        "cumulative_capture_pct": tr(lang, "col_capture"),
                    }
                )
                .round(2),
                width="stretch",
                hide_index=True,
            )

    # Customer Segments
    cp = tables.get("cluster_profiles")
    ss = tables.get("segment_strategy")
    if cp is not None and not cp.empty:
        st.markdown(
            f'<div style="font-size:0.95rem; font-weight:600; color:{INK}; margin:0.4rem 0 0.15rem 0;">'
            f'{html.escape(tr(lang, "seg_title"))}</div>'
            f'<div style="font-size:0.77rem; color:{INK_SUB}; margin:0 0 0.55rem 0; line-height:1.45;">'
            f'{tr(lang, "seg_guide")}</div>',
            unsafe_allow_html=True,
        )
        merged_seg = cp.merge(ss[["persona", "action", "goal"]], on="persona", how="left") if ss is not None else cp
        merged_seg = merged_seg.sort_values("value_score", ascending=False).reset_index(drop=True)
        scols = st.columns(len(merged_seg), gap="medium")
        badge_map = {"Champions": "pill-green", "Promising": "pill-blue", "Dormant": "pill-neutral"}
        seg_strat = SEGMENT_STRATEGY_I18N[lang]
        for col_ui, (_, row) in zip(scols, merged_seg.iterrows()):
            persona = str(row["persona"])
            pill_cls = badge_map.get(persona, "pill-neutral")
            action_txt = html.escape(seg_strat.get(persona, str(row.get("action", ""))))
            with col_ui:
                render_html(
                    f"""
                    <div class="persona-card">
                      <div class="persona-head">
                        <span class="persona-name">{html.escape(persona)}</span>
                        <span class="pill {pill_cls}">{html.escape(tr(lang, 'seg_buyers', pct=row['customer_share_pct']))}</span>
                      </div>
                      <div style="font-size:0.78rem; color:{MUTED};">
                        {html.escape(tr(lang, 'seg_meta', cust=int(row['customers']), rev=row['revenue_share_pct']))}
                      </div>
                      <div class="persona-metrics">
                        <div>
                          <div class="persona-m-lbl">{html.escape(tr(lang, 'seg_recency'))}</div>
                          <div class="persona-m-val">{html.escape(tr(lang, 'seg_days', v=row['mean_recency']))}</div>
                        </div>
                        <div>
                          <div class="persona-m-lbl">{html.escape(tr(lang, 'seg_freq'))}</div>
                          <div class="persona-m-val">{html.escape(tr(lang, 'seg_orders', v=row['mean_frequency']))}</div>
                        </div>
                        <div>
                          <div class="persona-m-lbl">{html.escape(tr(lang, 'seg_spend'))}</div>
                          <div class="persona-m-val">{format_brl(row['mean_monetary'])}</div>
                        </div>
                        <div>
                          <div class="persona-m-lbl">{html.escape(tr(lang, 'seg_rev_share'))}</div>
                          <div class="persona-m-val">{row['revenue_share_pct']:.1f}%</div>
                        </div>
                      </div>
                      <div class="persona-act"><strong>{html.escape(tr(lang, 'seg_strategy'))}</strong> {action_txt}</div>
                    </div>
                    """
                )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # Apriori & Delivery Regression
    a_left, a_right = st.columns([1.15, 1.0], gap="large")
    with a_left:
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{tr(lang, "ap_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "ap_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "ap_guide")}</div>'
            )
            ar = tables.get("association_rules")
            if ar is not None and not ar.empty:
                min_lift = st.slider(tr(lang, "ap_slider"), min_value=1.2, max_value=4.5, value=1.5, step=0.1)
                ar_f = ar[ar["lift"] >= min_lift].sort_values("lift", ascending=False).copy()
                if ar_f.empty:
                    st.info(tr(lang, "ap_empty"))
                else:
                    ar_f["pair"] = ar_f["antecedent"].map(format_category) + " → " + ar_f["consequent"].map(format_category)
                    max_supp = max(float(ar_f["support"].max()) * 1.15, 0.03)
                    sc = (
                        alt.Chart(ar_f)
                        .mark_circle(opacity=0.85, stroke=OLIST_BLUE_DARK, strokeWidth=0.6)
                        .encode(
                            x=alt.X("support:Q", title=tr(lang, "ap_xaxis"), scale=alt.Scale(domain=[0, max_supp]), axis=alt.Axis(format=".1%", gridColor="#F0F2F5")),
                            y=alt.Y("confidence:Q", title=tr(lang, "ap_yaxis"), scale=alt.Scale(domain=[0, 1.0]), axis=alt.Axis(format=".0%", gridColor="#F0F2F5")),
                            size=alt.Size("lift:Q", scale=alt.Scale(range=[80, 380]), legend=None),
                            color=alt.Color(
                                "lift:Q",
                                scale=alt.Scale(scheme="blues"),
                                legend=alt.Legend(orient="top", title=tr(lang, "ap_legend")),
                            ),
                            tooltip=[
                                alt.Tooltip("pair:N", title=tr(lang, "ap_col_rule")),
                                alt.Tooltip("support:Q", title="Support", format=".3f"),
                                alt.Tooltip("confidence:Q", title="Confidence", format=".3f"),
                                alt.Tooltip("lift:Q", title=tr(lang, "ap_legend"), format=".2f"),
                            ],
                        )
                        .properties(height=230)
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(sc, width="stretch")

    with a_right:
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{tr(lang, "reg_title")}</span></div>'
                f'<span class="sec-hint">{tr(lang, "reg_hint")}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "reg_guide")}</div>'
            )
            rr = tables.get("regression_results")
            if rr is not None and not rr.empty:
                reg_chart = (
                    alt.Chart(rr)
                    .mark_bar(height=22, color=OLIST_BLUE, opacity=0.88, cornerRadiusEnd=3)
                    .encode(
                        y=alt.Y(
                            "model:N",
                            sort=list(rr["model"]),
                            title=None,
                            axis=alt.Axis(labelFontSize=11, labelLimit=170, labelOverlap=False, labelPadding=8, domain=False, ticks=False),
                        ),
                        x=alt.X("mae_days:Q", title=tr(lang, "reg_xaxis"), scale=alt.Scale(domain=[0, 6.0]), axis=alt.Axis(gridColor="#F0F2F5")),
                        tooltip=[
                            alt.Tooltip("model:N", title=tr(lang, "col_model")),
                            alt.Tooltip("mae_days:Q", title="MAE", format=".2f"),
                            alt.Tooltip("rmse_days:Q", title="RMSE", format=".2f"),
                            alt.Tooltip("r2:Q", title="R²", format=".3f"),
                        ],
                    )
                )
                reg_lbl = (
                    alt.Chart(rr)
                    .mark_text(align="left", dx=5, fontSize=11, fontWeight="bold", color=INK)
                    .encode(
                        y=alt.Y("model:N", sort=list(rr["model"])),
                        x="mae_days:Q",
                        text=alt.Text("mae_days:Q", format=".2f"),
                    )
                )
                st.altair_chart((reg_chart + reg_lbl).properties(height=155).configure_view(strokeWidth=0), width="stretch")
                rr_tbl = rr[["model", "mae_days", "rmse_days", "r2", "mae_improvement_vs_baseline_pct"]].copy()
                rr_tbl["model"] = rr_tbl["model"].replace({"Hist Gradient Boosting": "Hist GB", "Linear Regression": "Linear Reg."})
                rr_tbl["mae_days"] = rr_tbl["mae_days"].round(2)
                rr_tbl["rmse_days"] = rr_tbl["rmse_days"].round(2)
                rr_tbl["r2"] = rr_tbl["r2"].round(3)
                rr_tbl["mae_improvement_vs_baseline_pct"] = rr_tbl["mae_improvement_vs_baseline_pct"].round(1)
                st.dataframe(
                    rr_tbl.rename(
                        columns={
                            "model": tr(lang, "col_model"),
                            "mae_days": "MAE",
                            "rmse_days": "RMSE",
                            "r2": "R²",
                            "mae_improvement_vs_baseline_pct": tr(lang, "reg_col_gain"),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

    ar = tables.get("association_rules")
    if ar is not None and not ar.empty:
        ar_all = ar.sort_values("lift", ascending=False).copy()
        ar_all["pair"] = ar_all["antecedent"].map(format_category) + " → " + ar_all["consequent"].map(format_category)
        with st.expander(tr(lang, "ap_exp_tbl")):
            st.dataframe(
                ar_all[["pair", "support", "confidence", "lift"]]
                .rename(
                    columns={
                        "pair": tr(lang, "ap_col_rule"),
                        "support": "Support",
                        "confidence": "Confidence",
                        "lift": tr(lang, "ap_legend"),
                    }
                )
                .round(3),
                width="stretch",
                hide_index=True,
            )

    recs = tables.get("recommendations")
    if recs is not None and not recs.empty:
        st.markdown(
            f'<div style="font-size:0.95rem; font-weight:600; color:{INK}; margin:0.65rem 0 0.12rem 0;">'
            f'{html.escape(tr(lang, "rec_title"))}</div>'
            f'<div style="font-size:0.77rem; color:{INK_SUB}; margin:0 0 0.35rem 0;">'
            f'{html.escape(tr(lang, "rec_guide"))}</div>',
            unsafe_allow_html=True,
        )
        cards = []
        for _, r in recs.iterrows():
            raw_domain = str(r["domain"])
            if lang == "id" and raw_domain in RECOMMENDATIONS_ID:
                loc = RECOMMENDATIONS_ID[raw_domain]
                dom_txt, find_txt, act_txt, kpi_txt = loc["domain"], loc["finding"], loc["action"], loc["kpi"]
            else:
                dom_txt = raw_domain
                find_txt = str(r["empirical_finding"])
                act_txt = str(r["recommended_action"])
                kpi_txt = str(r["primary_kpi"])
            cards.append(
                f'<div class="rec-card">'
                f'<div class="rec-domain">{html.escape(dom_txt)}</div>'
                f'<div class="rec-finding">{html.escape(find_txt)}</div>'
                f'<div class="rec-action"><strong>{html.escape(tr(lang, "rec_action_lbl"))}</strong> {html.escape(act_txt)}</div>'
                f'<div class="rec-kpi"><strong>{html.escape(tr(lang, "rec_kpi_lbl"))}</strong> {html.escape(kpi_txt)}</div>'
                f'</div>'
            )
        render_html(f'<div class="rec-grid">{"".join(cards)}</div>')

    with st.expander(tr(lang, "audit_exp")):
        st.caption(tr(lang, "audit_cap"))
        st.write(
            f"**{tr(lang, 'audit_models')}:** {', '.join(bundle['models'].keys())}  \n"
            f"**{tr(lang, 'audit_ann')}:** `{bundle['ann_status']}`  \n"
            f"**{tr(lang, 'audit_trained')}:** `{bundle['trained_on']}`  \n"
            f"**{tr(lang, 'audit_sklearn')}:** `{bundle['sklearn_version']}`  \n"
            f"**{tr(lang, 'audit_feats')}:** `{len(bundle['features'])}` ({tr(lang, 'audit_feats_note')}: `boleto`, `AC`)"
        )
        rep = tables.get("reproducibility")
        if rep is not None and not rep.empty:
            st.markdown("\n".join(f"- **{r['item']}:** `{r['value']}`" for _, r in rep.iterrows()))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    inject_css()
    bundle = get_bundle()
    tables = get_tables()
    ref = get_reference()

    init_state(ref["categories"])
    lang = render_language_bar()
    render_header(ref["kpis"], tables, lang)

    tab_sim, tab_batch, tab_analytics = st.tabs(
        [tr(lang, "tab_sim"), tr(lang, "tab_batch"), tr(lang, "tab_analytics")]
    )
    with tab_sim:
        render_simulator_tab(bundle, tables, ref, lang)
    with tab_batch:
        render_batch_tab(bundle, ref, lang)
    with tab_analytics:
        render_analytics_tab(bundle, tables, ref, lang)


if __name__ == "__main__":
    main()
