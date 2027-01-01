"""Olist Seller Intelligence — Bilingual (ID / EN) Marketplace Order Retention Console."""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from checkout_ui import render_checkout
from customer_ui import render_customers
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


def svg_icon(name: str, size: int = 15, color: str = OLIST_BLUE) -> str:
    """Clean Lucide-style stroke SVG icons (no emoji clutter)."""
    paths = {
        "bag": '<path d="M6 2L3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/>',
        "truck": '<rect x="1" y="3" width="15" height="13" rx="1"/><polygon points="16 8 20 8 23 11 23 16 16 16 16 8"/><circle cx="5.5" cy="18.5" r="2.5"/><circle cx="18.5" cy="18.5" r="2.5"/>',
        "card": '<rect x="1" y="4" width="22" height="16" rx="2"/><line x1="1" y1="10" x2="23" y2="10"/>',
        "bundle": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
        "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
        "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
        "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
        "crown": '<path d="M2 18L4 6l5 5 3-6 3 6 5-5 2 12H2z"/>',
        "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
        "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    }
    body = paths.get(name, paths["target"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    )


def render_order_journey_svg(
    state_code: str,
    distance_km: float,
    est_days: float,
    deliv_days: float,
    is_late: bool,
    pay_short: str,
    n_items: int,
    review_score: int,
    lang: str,
) -> str:
    """Interactive marketplace fulfillment pipeline SVG reacting live to order inputs."""
    delay = deliv_days - est_days
    if is_late:
        track_col, bg_col, status_txt = RED, "#FEF6F5", (f"+{delay:.1f}h telat" if lang == "id" else f"+{delay:.1f}d late")
    elif delay <= -1.0:
        track_col, bg_col, status_txt = GREEN, "#F2FBF6", (f"{abs(delay):.1f}h lebih cepat" if lang == "id" else f"{abs(delay):.1f}d early")
    else:
        track_col, bg_col, status_txt = AMBER, "#FFFBF2", ("Tepat waktu" if lang == "id" else "On time")

    lbl_cart = "Keranjang" if lang == "id" else "Cart"
    lbl_pay = "Bayar" if lang == "id" else "Pay"
    lbl_ship = "Kirim" if lang == "id" else "Ship"
    lbl_done = "Ulasan" if lang == "id" else "Review"
    safe_pay = html.escape(pay_short[:10])
    safe_state = html.escape(state_code)
    route_txt = f"{safe_state} · {distance_km:.0f} km"
    days_txt = f"{deliv_days:.1f}d / {est_days:.1f}d"

    return (
        f'<svg viewBox="0 0 380 86" width="100%" height="86" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:{bg_col}; border:1px solid {track_col}33; border-radius:9px; display:block; margin-bottom:0.7rem;">'
        # Connecting pipeline lines
        f'<line x1="62" y1="36" x2="126" y2="36" stroke="{OLIST_BLUE}" stroke-width="2.2"/>'
        f'<line x1="154" y1="36" x2="226" y2="36" stroke="{track_col}" stroke-width="2.2" stroke-dasharray="4 3"/>'
        f'<line x1="254" y1="36" x2="318" y2="36" stroke="{track_col}" stroke-width="2.2"/>'
        # Route pill above middle segment
        f'<rect x="148" y="10" width="84" height="16" rx="8" fill="#FFFFFF" stroke="{track_col}55" stroke-width="0.9"/>'
        f'<text x="190" y="21" text-anchor="middle" font-size="8" font-weight="700" fill="{track_col}" font-family="Inter, Segoe UI, sans-serif">{html.escape(status_txt)}</text>'
        # Node 1: Cart
        f'<circle cx="48" cy="36" r="14" fill="#FFFFFF" stroke="{OLIST_BLUE}" stroke-width="2"/>'
        f'<text x="48" y="40" text-anchor="middle" font-size="9" font-weight="700" fill="{OLIST_BLUE}" font-family="Inter, Segoe UI, sans-serif">{n_items}×</text>'
        f'<text x="48" y="61" text-anchor="middle" font-size="8.5" font-weight="600" fill="{INK}" font-family="Inter, Segoe UI, sans-serif">{lbl_cart}</text>'
        f'<text x="48" y="73" text-anchor="middle" font-size="7.5" fill="{MUTED}" font-family="Inter, Segoe UI, sans-serif">items</text>'
        # Node 2: Payment
        f'<circle cx="140" cy="36" r="14" fill="#FFFFFF" stroke="{OLIST_BLUE}" stroke-width="2"/>'
        f'<rect x="132" y="31" width="16" height="10" rx="1.8" fill="none" stroke="{OLIST_BLUE}" stroke-width="1.6"/>'
        f'<line x1="132" y1="34.5" x2="148" y2="34.5" stroke="{OLIST_BLUE}" stroke-width="1.4"/>'
        f'<text x="140" y="61" text-anchor="middle" font-size="8.5" font-weight="600" fill="{INK}" font-family="Inter, Segoe UI, sans-serif">{lbl_pay}</text>'
        f'<text x="140" y="73" text-anchor="middle" font-size="7.5" fill="{MUTED}" font-family="Inter, Segoe UI, sans-serif">{safe_pay}</text>'
        # Node 3: Transit / Delivery
        f'<circle cx="240" cy="36" r="14" fill="#FFFFFF" stroke="{track_col}" stroke-width="2"/>'
        f'<text x="240" y="40" text-anchor="middle" font-size="8.2" font-weight="700" fill="{track_col}" font-family="Inter, Segoe UI, sans-serif">{safe_state}</text>'
        f'<text x="240" y="61" text-anchor="middle" font-size="8.5" font-weight="600" fill="{INK}" font-family="Inter, Segoe UI, sans-serif">{lbl_ship} · {days_txt}</text>'
        f'<text x="240" y="73" text-anchor="middle" font-size="7.5" fill="{MUTED}" font-family="Inter, Segoe UI, sans-serif">{route_txt}</text>'
        # Node 4: Review
        f'<circle cx="332" cy="36" r="14" fill="#FFFFFF" stroke="{track_col}" stroke-width="2"/>'
        f'<circle cx="332" cy="36" r="14" fill="{track_col}" fill-opacity="0.1"/>'
        f'<text x="332" y="40" text-anchor="middle" font-size="9" font-weight="700" fill="{track_col}" font-family="Inter, Segoe UI, sans-serif">{review_score}★</text>'
        f'<text x="332" y="61" text-anchor="middle" font-size="8.5" font-weight="600" fill="{INK}" font-family="Inter, Segoe UI, sans-serif">{lbl_done}</text>'
        f'<text x="332" y="73" text-anchor="middle" font-size="7.5" fill="{MUTED}" font-family="Inter, Segoe UI, sans-serif">{review_score}/5</text>'
        '</svg>'
    )


def inject_css() -> None:
    render_html(
        f"""
        <style>


        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {INK};
        }}
        .stApp {{ background-color: {CANVAS}; }}
        #MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; height: 0; }}
        header[data-testid="stHeader"] {{ background: transparent; height: 0; min-height: 0; }}
        .block-container {{
            max-width: 1320px;
            padding: 1.05rem 1.5rem 3rem 1.5rem;
        }}
        /* Language switcher aligned flush-right with topbar */
        div[data-testid="stSegmentedControl"] {{
            display: flex;
            justify-content: flex-end;
            width: 100%;
        }}
        div[data-testid="stSegmentedControl"] > div {{
            margin-left: auto;
        }}
        /* Section icon chip */
        .sec-title-wrap {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .icon-chip {{
            width: 24px;
            height: 24px;
            border-radius: 6px;
            background: #EEF2FF;
            color: {OLIST_BLUE};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .icon-chip-lg {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            background: #EEF2FF;
            color: {OLIST_BLUE};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .rec-head-row {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin-bottom: 0.42rem;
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
            margin-bottom: 1.0rem;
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

        /* Tabs & unified top nav bar */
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

        /* Equal-height sibling bordered cards (Streamlit 1.68 DOM: stColumn > stVerticalBlock > stLayoutWrapper > stVerticalBlock) */
        div[data-testid="stHorizontalBlock"] {{
            align-items: stretch;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"]:only-child {{
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"]:only-child > div[data-testid="stVerticalBlock"] {{
            flex: 1 1 auto !important;
            height: 100% !important;
        }}
        /* Consistent subtle shadow & clean radius on bordered cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
        }}
        div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {{
            border-radius: 12px;
        }}
        .delta-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.16rem 0.5rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            margin-left: 0.45rem;
        }}
        .delta-pos {{ background: {GREEN_BG}; color: {GREEN}; border: 1px solid {GREEN_BD}; }}
        .delta-neg {{ background: {RED_BG}; color: {RED}; border: 1px solid {RED_BD}; }}
        .delta-zero {{ background: #F2F4F7; color: {INK_SUB}; border: 1px solid #D0D5DD; }}
        .wi-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.45rem 0 0.28rem 0;
            padding-top: 0.55rem;
            border-top: 1px solid #F0F2F5;
        }}
        .wi-title {{
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
        }}
        .wi-base {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {INK_SUB};
            font-variant-numeric: tabular-nums;
        }}
        .xsell-item-box {{
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.58rem 0.72rem;
            margin-bottom: 0.35rem;
        }}
        .xsell-cat {{ font-size: 0.83rem; font-weight: 600; color: {INK}; margin-bottom: 0.18rem; }}
        .xsell-stats {{ font-size: 0.715rem; color: {INK_SUB}; font-variant-numeric: tabular-nums; line-height: 1.38; }}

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

        /* Inline summary & status strips (balanced 3-column grid with breathing room) */
        .inline-summary {{
            display: grid;
            grid-template-columns: 0.82fr 1.08fr 1.5fr;
            gap: 0.75rem;
            align-items: center;
            background: #F8FAFC;
            border: 1px solid #E4E7EC;
            border-radius: 9px;
            padding: 0.68rem 0.95rem;
            margin: 0.55rem 0 0.35rem 0;
        }}
        .inline-summary > div:last-child {{
            text-align: right;
        }}
        .inline-summary > div:nth-child(2) {{
            text-align: center;
            border-left: 1px solid #E4E7EC;
            border-right: 1px solid #E4E7EC;
            padding: 0 0.5rem;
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

        /* Receipt card (clean inset header — never clips inside Streamlit 1.68 border cards) */
        .receipt-top {{
            border: 1px solid #DCE4FF;
            border-top: 3px solid {OLIST_BLUE};
            border-radius: 9px;
            padding: 0.78rem 0.95rem;
            margin-bottom: 0.78rem;
            background: #F8FAFF;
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
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            transition: opacity 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
        }}
        .persona-card.dim {{ opacity: 0.36; }}
        .persona-card.focus {{
            border-color: {OLIST_BLUE};
            box-shadow: 0 0 0 2px rgba(12, 41, 208, 0.13);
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

        /* Symmetrical 3 + 2 recommendations grid (zero empty 6th slot) */
        .rec-grid {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.45rem;
            align-items: stretch;
        }}
        .rec-card {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 0.92rem 1.05rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            grid-column: span 2;
        }}
        .rec-card.wide {{
            grid-column: span 3;
        }}
        @media (max-width: 820px) {{
            .rec-grid {{ grid-template-columns: 1fr; }}
            .rec-card, .rec-card.wide {{ grid-column: span 1; }}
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
        .rec-kpi {{ font-size: 0.71rem; color: {MUTED}; margin-top: auto; padding-top: 0.5rem; }}

        /* Receipt live signal checklist & state benchmark */
        .sig-section-title {{
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {MUTED};
            margin: 0.5rem 0 0.35rem 0;
            padding-top: 0.55rem;
            border-top: 1px solid #F0F2F5;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .sig-list {{
            display: flex;
            flex-direction: column;
            gap: 0.38rem;
            margin-bottom: 0.65rem;
        }}
        .sig-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.55rem;
            background: #F9FAFB;
            border: 1px solid #EAECF0;
            border-radius: 8px;
            padding: 0.44rem 0.65rem;
        }}
        .sig-row-left {{
            display: flex;
            align-items: center;
            gap: 0.48rem;
            font-size: 0.77rem;
            font-weight: 500;
            color: {INK};
        }}
        .sig-dot {{
            width: 8px;
            height: 8px;
            border-radius: 999px;
            flex-shrink: 0;
        }}
        .sig-verdict {{
            font-size: 0.71rem;
            font-weight: 600;
            padding: 0.14rem 0.48rem;
            border-radius: 999px;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .bench-mini-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.45rem;
            margin: 0.25rem 0 0.5rem 0;
        }}
        .bench-mini-cell {{
            background: #F8FAFF;
            border: 1px solid #E0E7FF;
            border-radius: 8px;
            padding: 0.48rem 0.55rem;
            text-align: center;
        }}
        .bench-mini-lbl {{
            font-size: 0.65rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {MUTED};
        }}
        .bench-mini-val {{
            font-size: 0.84rem;
            font-weight: 700;
            color: {INK};
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
        }}
        .bench-mini-sub {{
            font-size: 0.67rem;
            color: {INK_SUB};
            margin-top: 1px;
        }}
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
            min-height: 2.3rem;
            border-radius: 8px;
            border: 1px solid {BORDER};
            background: {SURFACE};
            color: {INK};
            font-size: 0.79rem;
            font-weight: 600;
            padding: 0.36rem 0.65rem;
            white-space: nowrap;
            transition: border-color 0.12s ease, background 0.12s ease, color 0.12s ease;
        }}
        .stButton > button[kind="secondary"]:hover {{ border-color: {OLIST_BLUE}; color: {OLIST_BLUE}; background: #F5F7FF; }}
        .stButton > button[kind="primary"] {{
            background: {OLIST_BLUE};
            border-color: {OLIST_BLUE};
            color: #FFFFFF;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: {OLIST_BLUE_DARK};
            border-color: {OLIST_BLUE_DARK};
            color: #FFFFFF;
        }}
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
    st.session_state["baseline_order"] = dict(order)
    st.session_state["baseline_order_meta"] = {
        "kind": kind,
        "preset_key": preset_key,
        "row_num": row_num,
        "city": st.session_state["active_order_city"],
    }


def snapshot_current_order_dict() -> dict[str, Any]:
    sub = float(st.session_state["w_price"])
    fr = float(st.session_state["w_freight"])
    pay_tot = (
        float(st.session_state["w_custom_pay_total"])
        if st.session_state.get("w_use_custom_pay", False)
        else sub + fr
    )
    return {
        "order_id": st.session_state.get("active_order_id", "CUSTOM-ORDER"),
        "customer_city": st.session_state.get("active_order_city", STATE_NAMES[st.session_state["w_state"]]),
        "customer_state": st.session_state["w_state"],
        "main_category": st.session_state["w_category"],
        "payment_type_main": _coerce_payment(st.session_state["w_payment"]),
        "payment_installments_max": int(st.session_state["w_installments"]),
        "total_price": sub,
        "total_freight": fr,
        "payment_value_total": pay_tot,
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


def set_baseline_cb() -> None:
    st.session_state["baseline_order"] = snapshot_current_order_dict()
    st.session_state["baseline_order_meta"] = {
        "kind": st.session_state.get("active_source_kind", "custom"),
        "preset_key": st.session_state.get("active_preset_key", ""),
        "row_num": int(st.session_state.get("active_row_num", 0)),
        "city": st.session_state.get("active_order_city", ""),
    }


def reset_to_baseline_cb(valid_categories: list[str]) -> None:
    base = st.session_state.get("baseline_order")
    meta = st.session_state.get("baseline_order_meta", {})
    if base:
        _apply_order_to_state(
            base,
            kind=str(meta.get("kind", "preset")),
            valid_categories=valid_categories,
            preset_key=str(meta.get("preset_key", "")),
            row_num=int(meta.get("row_num", 0)),
        )


def whatif_free_ship_cb() -> None:
    st.session_state["w_freight"] = 0.0
    if st.session_state.get("w_use_custom_pay", False):
        st.session_state["w_custom_pay_total"] = float(st.session_state["w_price"])
    mark_custom_cb()


def whatif_faster_cb() -> None:
    st.session_state["w_deliv_days"] = float(max(0.5, round(float(st.session_state["w_deliv_days"]) - 4.0, 1)))
    mark_custom_cb()


def whatif_five_star_cb() -> None:
    st.session_state["w_review"] = 5
    mark_custom_cb()


def add_cross_sell_cb(cat_slug: str, cat_stats: dict[str, Any], lang: str) -> None:
    info = cat_stats.get(cat_slug, {})
    add_price = float(info.get("med_price", 65.0))
    add_wt = int(round(float(info.get("med_weight", 450))))
    new_items = int(min(20, int(st.session_state["w_n_items"]) + 1))
    new_cats = int(min(new_items, int(st.session_state["w_n_cats"]) + 1))
    st.session_state["w_n_items"] = new_items
    st.session_state["w_n_cats"] = new_cats
    st.session_state["w_price"] = float(min(15000.0, round(float(st.session_state["w_price"]) + add_price, 2)))
    st.session_state["w_weight"] = int(min(40000, int(st.session_state["w_weight"]) + add_wt))
    if st.session_state.get("w_use_custom_pay", False):
        st.session_state["w_custom_pay_total"] = float(
            min(20000.0, round(float(st.session_state["w_custom_pay_total"]) + add_price, 2))
        )
    st.session_state["xsell_toast_msg"] = tr(lang, "xsell_added_toast", cat=format_category(cat_slug))
    mark_custom_cb()


def reset_thr_cb(default_thr: float) -> None:
    st.session_state["w_thr_override"] = float(round(default_thr, 3))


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
    if "nav_view" not in st.session_state:
        st.session_state["nav_view"] = "checkout"
    if "w_category" not in st.session_state:
        first_name = "SP Perfumery · 5★"
        _apply_order_to_state(CURATED_PRESETS[first_name], "preset", valid_categories, preset_key=first_name)
    if "baseline_order" not in st.session_state:
        st.session_state["baseline_order"] = snapshot_current_order_dict()
        st.session_state["baseline_order_meta"] = {
            "kind": st.session_state.get("active_source_kind", "preset"),
            "preset_key": st.session_state.get("active_preset_key", "SP Perfumery · 5★"),
            "row_num": int(st.session_state.get("active_row_num", 0)),
            "city": st.session_state.get("active_order_city", ""),
        }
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
                scale=alt.Scale(domain=[0, 1.16]),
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


def build_batch_dist_chart(scores: np.ndarray, thr: float, lang: str) -> alt.Chart:
    df = pd.DataFrame({"score": np.asarray(scores, dtype=float)})
    hist = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=OLIST_BLUE, opacity=0.84)
        .encode(
            x=alt.X(
                "score:Q",
                bin=alt.Bin(maxbins=20, extent=[0, 1]),
                title=tr(lang, "batch_dist_x"),
                axis=alt.Axis(gridColor="#F0F2F5", labelFontSize=10.5, titleColor=MUTED),
            ),
            y=alt.Y("count():Q", title=tr(lang, "batch_dist_y"), axis=alt.Axis(gridColor="#F0F2F5", labelFontSize=10.5, titleColor=MUTED)),
            tooltip=[
                alt.Tooltip("score:Q", bin=alt.Bin(maxbins=20, extent=[0, 1]), title="Score bin"),
                alt.Tooltip("count():Q", title=tr(lang, "batch_dist_y")),
            ],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color=RED, strokeDash=[4, 3], strokeWidth=2).encode(x="x:Q")
    lbl = (
        alt.Chart(pd.DataFrame({"x": [thr], "t": [f"thr {thr:.2f}"]}))
        .mark_text(align="left", dx=5, fontSize=10.5, fontWeight="bold", color=RED)
        .encode(x="x:Q", y=alt.value(10), text="t:N")
    )
    return (hist + rule + lbl).properties(height=165).configure_view(strokeWidth=0)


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
    spacer, lang_col = st.columns([6.15, 0.85], gap="small", vertical_alignment="center")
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

    pcols = st.columns([1.05, 1.05, 1.05, 1.05, 1.05, 1.25], gap="small", vertical_alignment="center")
    active_preset = st.session_state.get("active_preset_key", "") if st.session_state.get("active_source_kind") == "preset" else ""
    for idx, pname in enumerate(CURATED_PRESETS.keys()):
        with pcols[idx]:
            st.button(
                pname,
                key=f"preset_{idx}",
                type="primary" if active_preset == pname else "secondary",
                width="stretch",
                on_click=load_preset_cb,
                args=(pname, categories),
                help=preset_subs[pname],
            )
    with pcols[4]:
        st.button(
            tr(lang, "btn_random_order"),
            key="preset_random",
            type="primary" if st.session_state.get("active_source_kind") == "dataset" else "secondary",
            width="stretch",
            disabled=sample_pool.empty,
            on_click=load_random_order_cb,
            args=(sample_pool, categories),
            help=tr(lang, "btn_random_help"),
        )
    with pcols[5]:
        active_lbl = html.escape(active_preset_display(lang))
        render_html(
            f'<div style="text-align:right; font-size:0.75rem; color:{MUTED}; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">'
            f'{html.escape(tr(lang, "preset_loaded"))} <strong style="color:{INK};">{active_lbl}</strong></div>'
        )

    if st.session_state.get("xsell_toast_msg"):
        st.toast(st.session_state.pop("xsell_toast_msg"))

    left_col, right_col = st.columns([1.14, 1.0], gap="medium")

    # -------- Left: Marketplace Checkout Builder --------
    with left_col:
        # 01 Basket & Product
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div class="sec-title-wrap"><span class="icon-chip">{svg_icon("bag", 14)}</span><span class="sec-num">01</span><span class="sec-title">{tr(lang, "s1_title")}</span></div>'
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
                  <div style="font-size:0.74rem; color:{MUTED}; line-height:1.35;">
                    {html.escape(cat_bench)}
                  </div>
                </div>
                """
            )

        # 02 Shipping & Fulfillment
        with st.container(border=True):
            render_html(
                f'<div class="sec-head">'
                f'<div class="sec-title-wrap"><span class="icon-chip">{svg_icon("truck", 14)}</span><span class="sec-num">02</span><span class="sec-title">{tr(lang, "s2_title")}</span></div>'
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
                f'<div class="sec-title-wrap"><span class="icon-chip">{svg_icon("card", 14)}</span><span class="sec-num">03</span><span class="sec-title">{tr(lang, "s3_title")}</span></div>'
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
                f'<div class="sec-title-wrap"><span class="icon-chip">{svg_icon("bundle", 14)}</span><span class="sec-title">{tr(lang, "xsell_title")}</span></div>'
                f'<span class="sec-hint">{html.escape(tr(lang, "xsell_hint", cat=cat_pretty))}</span>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "xsell_guide")}</div>'
            )
            matched_rules = get_cross_sell_rules(cat_slug, tables.get("association_rules"), limit=3)
            if not matched_rules.empty:
                xcols = st.columns(len(matched_rules), gap="small")
                for col_x, (_, rule) in zip(xcols, matched_rules.iterrows()):
                    cons_slug = str(rule["consequent"])
                    cons = html.escape(format_category(cons_slug))
                    stats_html = tr(
                        lang,
                        "xsell_stats",
                        conf=float(rule["confidence"]) * 100.0,
                        lift=float(rule["lift"]),
                        supp=float(rule["support"]) * 100.0,
                    )
                    with col_x:
                        render_html(
                            f'<div class="xsell-item-box">'
                            f'<div class="xsell-cat">+ {cons}</div>'
                            f'<div class="xsell-stats">{stats_html}</div>'
                            f'</div>'
                        )
                        st.button(
                            tr(lang, "xsell_add_btn"),
                            key=f"xsell_add_{cat_slug}_{cons_slug}",
                            width="stretch",
                            on_click=add_cross_sell_cb,
                            args=(cons_slug, cat_stats, lang),
                        )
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
            render_html(
                render_order_journey_svg(
                    state_code=order_dict["customer_state"],
                    distance_km=float(order_dict["distance_km"]),
                    est_days=float(order_dict["estimated_delivery_days"]),
                    deliv_days=float(order_dict["delivery_duration_days"]),
                    is_late=bool(derived["is_late_delivery"] > 0),
                    pay_short=SHORT_PAY_I18N[lang].get(order_dict["payment_type_main"], order_dict["payment_type_main"]),
                    n_items=int(order_dict["n_items"]),
                    review_score=int(order_dict["review_score"]),
                    lang=lang,
                )
            )

            available_models = list(preds.keys())
            default_idx = available_models.index("Logistic Regression") if "Logistic Regression" in available_models else 0
            primary_model = st.selectbox(
                tr(lang, "lbl_primary_model"),
                options=available_models,
                index=default_idx,
                key="ui_primary_model",
                help=tr(lang, "help_primary_model"),
            )
            primary_score = float(preds[primary_model][0])
            model_default_thr = float(thresholds.get(primary_model, 0.5))
            if st.session_state.get("last_primary_model") != primary_model or "w_thr_override" not in st.session_state:
                st.session_state["last_primary_model"] = primary_model
                st.session_state["w_thr_override"] = float(round(model_default_thr, 3))

            t_col1, t_col2 = st.columns([3.1, 1.0], vertical_alignment="bottom", gap="small")
            with t_col1:
                primary_thr = float(
                    st.slider(
                        tr(lang, "lbl_thr_override"),
                        min_value=0.10,
                        max_value=0.90,
                        step=0.01,
                        key="w_thr_override",
                        help=tr(lang, "help_thr_override"),
                    )
                )
            with t_col2:
                st.button(
                    tr(lang, "btn_reset_thr"),
                    key="btn_reset_thr",
                    width="stretch",
                    on_click=reset_thr_cb,
                    args=(model_default_thr,),
                )

            # Live baseline delta score calculation
            base_order = st.session_state.get("baseline_order", order_dict)
            X_base = build_feature_row(base_order, bundle["features"])
            base_preds = predict_all_models(X_base, bundle)
            base_score = float(base_preds[primary_model][0])
            delta_score = primary_score - base_score
            if abs(delta_score) < 0.0005:
                delta_cls, delta_txt = "delta-zero", tr(lang, "delta_same")
            elif delta_score > 0:
                delta_cls, delta_txt = "delta-pos", tr(lang, "delta_vs_base", d=delta_score)
            else:
                delta_cls, delta_txt = "delta-neg", tr(lang, "delta_vs_base", d=delta_score)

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
                  <div>
                    <span class="score-num">{primary_score:.3f}</span>
                    <span class="delta-pill {delta_cls}">{html.escape(delta_txt)}</span>
                  </div>
                  <div style="padding-bottom:0.2rem;">{flag_pill}</div>
                </div>
                <div style="font-size:0.74rem; color:{MUTED}; margin-top:-0.45rem; margin-bottom:0.35rem;">
                  {html.escape(model_descs.get(primary_model, ""))}
                </div>
                <div style="font-size:0.725rem; color:{INK_SUB}; line-height:1.42; margin-bottom:0.25rem;">
                  {tr(lang, 'score_explainer')}
                </div>
                <div class="wi-head">
                  <span class="wi-title">{html.escape(tr(lang, 'wi_title'))}</span>
                  <span class="wi-base">{html.escape(tr(lang, 'base_score_lbl', s=base_score))}</span>
                </div>
                """
            )
            w_row1 = st.columns(3, gap="small")
            w_row1[0].button(tr(lang, "wi_free_ship"), key="wi_free", width="stretch", on_click=whatif_free_ship_cb)
            w_row1[1].button(tr(lang, "wi_faster"), key="wi_fast", width="stretch", on_click=whatif_faster_cb)
            w_row1[2].button(tr(lang, "wi_five_star"), key="wi_5star", width="stretch", on_click=whatif_five_star_cb)
            w_row2 = st.columns(2, gap="small")
            w_row2[0].button(tr(lang, "wi_set_base"), key="wi_set", width="stretch", on_click=set_baseline_cb, help=tr(lang, "wi_set_base_help"))
            w_row2[1].button(tr(lang, "wi_reset_base"), key="wi_rst", width="stretch", on_click=reset_to_baseline_cb, args=(categories,))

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

            # Live Order Signal Checklist & State Benchmark (fills Receipt card with real diagnostics)
            fr_r = float(derived["freight_ratio"])
            del_d = float(derived["delivery_delay_days"])
            rev_s = int(order_dict["review_score"])
            n_dc = int(order_dict["n_distinct_categories"])
            pay_m = order_dict["payment_type_main"]

            sig_rows_data = [
                (
                    "truck",
                    "Pengiriman" if lang == "id" else "Delivery SLA",
                    (f"+{del_d:.1f}h telat" if lang == "id" else f"+{del_d:.1f}d late")
                    if del_d > 0
                    else ((f"{abs(del_d):.1f}h lebih cepat" if lang == "id" else f"{abs(del_d):.1f}d early") if del_d <= -1 else ("Tepat waktu" if lang == "id" else "On time")),
                    RED if del_d > 0 else (GREEN if del_d <= -1 else AMBER),
                    RED_BG if del_d > 0 else (GREEN_BG if del_d <= -1 else AMBER_BG),
                ),
                (
                    "star",
                    "Ulasan Pembeli" if lang == "id" else "Buyer Review",
                    f"{rev_s}★ · " + (("Positif" if lang == "id" else "Positive") if rev_s >= 4 else (("Netral" if lang == "id" else "Neutral") if rev_s == 3 else ("Berisiko" if lang == "id" else "At risk"))),
                    GREEN if rev_s >= 4 else (AMBER if rev_s == 3 else RED),
                    GREEN_BG if rev_s >= 4 else (AMBER_BG if rev_s == 3 else RED_BG),
                ),
                (
                    "bag",
                    "Rasio Ongkir" if lang == "id" else "Freight Ratio",
                    f"{fr_r * 100:.0f}% · " + (("Ringan" if lang == "id" else "Low") if fr_r <= 0.20 else (("Sedang" if lang == "id" else "Mid") if fr_r <= 0.40 else ("Tinggi" if lang == "id" else "High"))),
                    GREEN if fr_r <= 0.20 else (AMBER if fr_r <= 0.40 else RED),
                    GREEN_BG if fr_r <= 0.20 else (AMBER_BG if fr_r <= 0.40 else RED_BG),
                ),
                (
                    "bundle",
                    "Multi-Kategori" if lang == "id" else "Cross-Category",
                    f"{n_dc} " + ("kategori" if lang == "id" else "cat."),
                    GREEN if n_dc >= 2 else "#475467",
                    GREEN_BG if n_dc >= 2 else "#F2F4F7",
                ),
                (
                    "card",
                    "Pembayaran" if lang == "id" else "Payment Type",
                    SHORT_PAY_I18N[lang].get(pay_m, pay_m),
                    OLIST_BLUE if pay_m in ("credit_card", "debit_card") else "#475467",
                    "#EEF2FF" if pay_m in ("credit_card", "debit_card") else "#F2F4F7",
                ),
            ]
            sig_html = "".join(
                f'<div class="sig-row">'
                f'<div class="sig-row-left">{svg_icon(ic, 13, fg)}<span>{html.escape(lbl)}</span></div>'
                f'<span class="sig-verdict" style="color:{fg}; background:{bg};">{html.escape(verdict)}</span>'
                f'</div>'
                for ic, lbl, verdict, fg, bg in sig_rows_data
            )

            st_ref = state_stats.get(order_dict["customer_state"], {})
            med_dist = float(st_ref.get("med_dist", 210.0))
            med_deliv = float(st_ref.get("med_deliv", 10.0))
            late_pct_st = float(st_ref.get("late_pct", 8.0))
            dist_diff = float(order_dict["distance_km"]) - med_dist
            deliv_diff = float(order_dict["delivery_duration_days"]) - med_deliv

            sig_heading = "Cek Sinyal Pesanan" if lang == "id" else "Order Signal Check"
            sig_live_tag = "Live"
            bench_heading = (
                f"vs Median Wilayah {order_dict['customer_state']}"
                if lang == "id"
                else f"vs {order_dict['customer_state']} State Median"
            )
            lbl_b_dist = "Jarak" if lang == "id" else "Distance"
            lbl_b_dur = "Durasi" if lang == "id" else "Transit"
            lbl_b_late = "Telat Wilayah" if lang == "id" else "State Late"

            render_html(
                f"""
                <div class="sig-section-title">
                  <span>{html.escape(sig_heading)}</span>
                  <span style="color:{OLIST_BLUE};">{sig_live_tag}</span>
                </div>
                <div class="sig-list">{sig_html}</div>
                <div class="sig-section-title" style="margin-top:0.2rem;">
                  <span>{html.escape(bench_heading)}</span>
                  <span>{order_dict['customer_state']}</span>
                </div>
                <div class="bench-mini-grid">
                  <div class="bench-mini-cell">
                    <div class="bench-mini-lbl">{lbl_b_dist}</div>
                    <div class="bench-mini-val">{dist_diff:+.0f} km</div>
                    <div class="bench-mini-sub">med {med_dist:.0f} km</div>
                  </div>
                  <div class="bench-mini-cell">
                    <div class="bench-mini-lbl">{lbl_b_dur}</div>
                    <div class="bench-mini-val">{deliv_diff:+.1f} d</div>
                    <div class="bench-mini-sub">med {med_deliv:.1f} d</div>
                  </div>
                  <div class="bench-mini-cell">
                    <div class="bench-mini-lbl">{lbl_b_late}</div>
                    <div class="bench-mini-val">{late_pct_st:.1f}%</div>
                    <div class="bench-mini-sub">hist. Olist</div>
                  </div>
                </div>
                <div class="honest-note">{tr(lang, "honest_note")}</div>
                """
            )

    # Full-width balanced 2-column diagnostics row (fixes narrow-card clipping & vertical imbalance)
    st.markdown("<div style='height:0.2rem;'></div>", unsafe_allow_html=True)
    d_left, d_right = st.columns([1.0, 1.08], gap="medium")
    with d_left:
        with st.container(border=True):
            comp_rows = []
            for mname, probs in preds.items():
                sc = float(probs[0])
                thr = primary_thr if mname == primary_model else float(thresholds.get(mname, 0.5))
                comp_rows.append(
                    {
                        "model": mname,
                        "score": sc,
                        "threshold": thr,
                        "status": tr(lang, "cmp_above") if sc >= thr else tr(lang, "cmp_below"),
                        "label_text": f"{sc:.3f} · thr {thr:.2f}",
                    }
                )
            render_html(
                f'<div class="sec-head">'
                f'<div><span class="sec-title">{html.escape(tr(lang, "cmp_title"))}</span></div>'
                f'</div>'
                f'<div class="sec-guide">{tr(lang, "cmp_desc")}</div>'
            )
            st.altair_chart(build_model_comparison_chart(pd.DataFrame(comp_rows), lang), width="stretch")
            if bundle["ann_status"] == "tensorflow_missing":
                st.caption(tr(lang, "ann_missing_cap"))

    with d_right:
        with st.container(border=True):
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
                render_html(
                    f'<div class="sec-head">'
                    f'<div><span class="sec-title">{html.escape(tr(lang, "drv_title"))}</span></div>'
                    f'</div>'
                    f'<div class="sec-guide">{drv_desc_html}</div>'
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
        bf1, bf2, bf3, bf4 = st.columns([1.15, 0.95, 1.9, 1.0], gap="small", vertical_alignment="bottom")
        with bf1:
            only_flagged = st.checkbox(tr(lang, "batch_only_flagged"), value=False)
        state_opts = [tr(lang, "batch_filter_all")] + (
            sorted(out_df["customer_state"].dropna().unique().tolist()) if "customer_state" in out_df.columns else []
        )
        with bf2:
            st_filter = st.selectbox(tr(lang, "batch_filter_state"), options=state_opts, key="ui_batch_st")

        keep_mask = pd.Series(True, index=out_df.index)
        if only_flagged and "flag_lr_tuned" in out_df.columns:
            keep_mask &= out_df["flag_lr_tuned"]
        if st_filter != tr(lang, "batch_filter_all") and "customer_state" in out_df.columns:
            keep_mask &= out_df["customer_state"] == st_filter

        view_df = out_df.loc[keep_mask].copy()
        if lr_col in view_df.columns:
            view_df = view_df.sort_values(lr_col, ascending=False)

        insp_labels = [
            f"{str(r['order_id'])[:10]} · {r.get('customer_state', '')} · LR {r.get(lr_col, 0.0):.3f}"
            for _, r in view_df.head(100).iterrows()
        ]
        with bf3:
            chosen_insp = st.selectbox(
                tr(lang, "batch_inspect_lbl"),
                options=insp_labels if insp_labels else ["—"],
                key="ui_batch_insp",
                disabled=not insp_labels,
            )
        with bf4:
            if st.button(
                tr(lang, "batch_btn_inspect"),
                type="primary",
                width="stretch",
                disabled=not insp_labels,
                key="btn_open_sim",
            ):
                orig_idx = view_df.index[insp_labels.index(chosen_insp)]
                row_raw = raw_df.loc[orig_idx].to_dict()
                _apply_order_to_state(row_raw, "dataset", ref["categories"], row_num=int(orig_idx) + 1)
                st.session_state["nav_view"] = "sim"
                st.rerun()

        if lr_col in view_df.columns and not view_df.empty:
            render_html(
                f'<div style="font-size:0.78rem; font-weight:600; color:{INK}; margin:0.4rem 0 0.08rem 0;">'
                f'{html.escape(tr(lang, "batch_dist_title"))}</div>'
                f'<div style="font-size:0.72rem; color:{INK_SUB}; margin-bottom:0.2rem;">'
                f'{tr(lang, "batch_dist_guide", thr=lr_thr)}</div>'
            )
            st.altair_chart(build_batch_dist_chart(view_df[lr_col].values, lr_thr, lang), width="stretch")

        display_df = view_df.copy()
        display_df["order_id"] = display_df["order_id"].astype(str).str.slice(0, 8)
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
        seg_opts = [tr(lang, "seg_all")] + merged_seg["persona"].astype(str).tolist()
        seg_sel = st.segmented_control(
            tr(lang, "seg_filter_lbl"),
            options=seg_opts,
            default=tr(lang, "seg_all"),
            key=f"ui_seg_hl_{lang}",
        )
        scols = st.columns(len(merged_seg), gap="medium")
        badge_map = {"Champions": "pill-green", "Promising": "pill-blue", "Dormant": "pill-neutral"}
        persona_icons = {"Champions": "crown", "Promising": "trend", "Dormant": "clock"}
        seg_strat = SEGMENT_STRATEGY_I18N[lang]
        for col_ui, (_, row) in zip(scols, merged_seg.iterrows()):
            persona = str(row["persona"])
            pill_cls = badge_map.get(persona, "pill-neutral")
            p_icon = svg_icon(persona_icons.get(persona, "users"), 15)
            action_txt = html.escape(seg_strat.get(persona, str(row.get("action", ""))))
            hl_cls = ""
            if seg_sel and seg_sel != tr(lang, "seg_all"):
                hl_cls = " focus" if persona == seg_sel else " dim"
            with col_ui:
                render_html(
                    f"""
                    <div class="persona-card{hl_cls}">
                      <div class="persona-head">
                        <span class="sec-title-wrap"><span class="icon-chip">{p_icon}</span><span class="persona-name">{html.escape(persona)}</span></span>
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
        rec_icons = {
            "Customer segmentation": "users",
            "Association rules": "bundle",
            "Repeat purchase prediction": "target",
            "Delivery performance": "truck",
            "Satisfaction": "star",
        }
        cards = []
        rec_rows = list(recs.iterrows())
        for idx_r, (_, r) in enumerate(rec_rows):
            raw_domain = str(r["domain"])
            if lang == "id" and raw_domain in RECOMMENDATIONS_ID:
                loc = RECOMMENDATIONS_ID[raw_domain]
                dom_txt, find_txt, act_txt, kpi_txt = loc["domain"], loc["finding"], loc["action"], loc["kpi"]
            else:
                dom_txt = raw_domain
                find_txt = str(r["empirical_finding"])
                act_txt = str(r["recommended_action"])
                kpi_txt = str(r["primary_kpi"])
            wide_cls = " wide" if (len(rec_rows) == 5 and idx_r >= 3) else ""
            r_icon = svg_icon(rec_icons.get(raw_domain, "target"), 16)
            cards.append(
                f'<div class="rec-card{wide_cls}">'
                f'<div class="rec-head-row"><span class="icon-chip-lg">{r_icon}</span><div class="rec-domain" style="margin-bottom:0;">{html.escape(dom_txt)}</div></div>'
                f'<div class="rec-finding">{html.escape(find_txt)}</div>'
                f'<div class="rec-action"><strong>{html.escape(tr(lang, "rec_action_lbl"))}</strong> {html.escape(act_txt)}</div>'
                f'<div class="rec-kpi"><strong>{html.escape(tr(lang, "rec_kpi_lbl"))}</strong> {html.escape(kpi_txt)}</div>'
                f'</div>'
            )
        render_html(f'<div class="rec-grid">{"".join(cards)}</div>')

    if not bundle["models"]:
        return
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
    tables = get_tables()
    ref = get_reference()

    init_state(ref["categories"])
    lang = render_language_bar()
    render_header(ref["kpis"], tables, lang)

    # Unified top navigation strip (enables direct jump from Batch -> Simulator)
    st.html("""<style>
    @media(max-width: 900px){
      .st-key-co_navigation [data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:1fr 1fr;gap:6px}
      .st-key-co_navigation [data-testid="stColumn"]{min-width:0!important;width:100%!important}
      .st-key-co_navigation button p{white-space:normal;font-size:12px}
      .block-container{padding:1rem!important}
      .olist-subnote,.olist-meta-strip{display:none!important}
    }
    </style>""")
    with st.container(key="co_navigation"):
        n0, nr, nb, n1, n2, n3 = st.columns(6, gap="small")
    for col_nav, view_key, lbl_key in [
        (n0, "checkout", "tab_checkout"),
        (nr, "rfm", "tab_rfm"),
        (nb, "basket", "tab_basket"),
        (n1, "sim", "tab_sim"),
        (n2, "batch", "tab_batch"),
        (n3, "analytics", "tab_analytics"),
    ]:
        if col_nav.button(
            tr(lang, lbl_key),
            key=f"nav_{view_key}",
            type="primary" if st.session_state["nav_view"] == view_key else "secondary",
            width="stretch",
        ):
            st.session_state["nav_view"] = view_key
            st.rerun()

    if st.session_state["nav_view"] == "checkout":
        render_checkout(lang)
        return

    if st.session_state["nav_view"] in ("rfm", "basket"):
        render_customers(st.session_state["nav_view"], lang)
        return

    st.warning(tr(lang, "archive_note"))
    try:
        bundle = get_bundle()
    except (OSError, ImportError, AttributeError, ValueError, TypeError):
        if st.session_state["nav_view"] != "analytics":
            st.info(
                "Model lama memerlukan outputs/models dan versi scikit-learn dari requirements.txt."
                if lang == "id" else
                "Historical models require outputs/models and the scikit-learn version from requirements.txt."
            )
            return
        # The descriptive tables can be explored without the legacy binaries.
        bundle = {"models": {}, "features": [], "ann_status": "unavailable",
                  "trained_on": "—", "sklearn_version": "—"}
    if st.session_state["nav_view"] == "sim":
        render_simulator_tab(bundle, tables, ref, lang)
    elif st.session_state["nav_view"] == "batch":
        render_batch_tab(bundle, ref, lang)
    else:
        render_analytics_tab(bundle, tables, ref, lang)


if __name__ == "__main__":
    main()
