"""Linked customer and basket views. All state and calculations are session-local."""

import json
from html import escape

import streamlit as st

from customer_insights import REPORT, direction, select_cells
from olist_core import format_brl, format_category

DAYS = ["1–30", "31–90", "91–180", "181+"]
BRL = ["<50", "50–<100", "100–<200", "200+"]
CSS = """
.ci-summary {background:#102454;color:white;border-radius:16px;padding:20px 22px;
    display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.ci-summary strong {font-size:clamp(20px,2vw,30px);letter-spacing:-.045em;display:block}
.ci-summary span {display:block;font-size:13px;color:#c9deff}
.ci-summary small {font-size:12px;color:#c9deff}
.st-key-ci_grid [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:5px!important;align-items:center}
.st-key-ci_grid [data-testid="stColumn"]{min-width:0!important;flex:1 1 0%!important}
.st-key-ci_grid button{width:100%;min-width:0!important;height:60px!important;
    padding:0!important;background:var(--bg)!important;color:var(--fg)!important;border:0!important}
.st-key-ci_grid button p{font-size:14px;font-variant-numeric:tabular-nums}
.st-key-ci_grid button[kind="primary"]{outline:3px solid #e6722e;outline-offset:-3px}
.st-key-ci_grid button:hover,.st-key-ci_rules button:hover{box-shadow:inset 0 0 0 2px #183aa0}
.st-key-ci_grid button:focus-visible,.st-key-ci_rules button:focus-visible{outline:3px solid #9e4400!important}
.ci-axis{font-weight:600;font-size:12px;text-align:center;color:#405074}
.st-key-ci_rules button{height:auto!important;min-height:46px!important;padding:8px 12px!important;
    background:linear-gradient(to right,#e0ebff var(--bar),white var(--bar))!important;color:#12254f!important;
    white-space:normal!important;justify-content:flex-start!important;text-align:left!important}
.st-key-ci_rules button p{font-size:14px;text-align:left}
.st-key-ci_rules button[kind="primary"]{border:2px solid #123fdc!important}
.st-key-ci_rules [data-testid="stVerticalBlock"],.st-key-ci_grid [data-testid="stVerticalBlock"]{gap:7px}
.st-key-ci_grid,.st-key-ci_rules,.st-key-ci_detail{background:white;border-radius:16px}
@media(max-width:700px){
  .ci-summary{padding:14px 12px;gap:6px}.ci-summary span{font-size:11px}
  .ci-summary strong{font-size:18px}.ci-summary small{font-size:10px}
  .st-key-ci_grid button p,.ci-axis{font-size:10px}
  .st-key-ci_grid [data-testid="stHorizontalBlock"]{gap:3px!important}
  .st-key-ci_rules button p{font-size:12px}
}
"""


def summary(items):
    cards = "".join(
        f"<div><span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(detail)}</small></div>"
        for label, value, detail in items
    )
    st.html(f'<div class="ci-summary">{cards}</div>')


def compact(value):
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def reset_rfm():
    st.session_state.ci_segment = "all"
    st.session_state.ci_metric = "customers"
    choose_cell(None)


def choose_cell(key=None):
    st.session_state.ci_selected = key


def axis(col, value):
    col.html(f'<div class="ci-axis">{escape(value)}</div>')


def rfm_view(data, t):
    st.markdown(
        "### " + t("Siapa yang paling sering kembali?", "Who comes back most often?")
    )
    st.caption(
        t(
            "RFM mengelompokkan pelanggan menurut waktu sejak pembelian terakhir, frekuensi pesanan, dan total pembayaran.",
            "RFM groups buyers by time since last purchase, order frequency and total payments.",
        )
    )
    population = select_cells(data).sum()
    left, right = st.columns([1.45, 1], gap="medium")
    with left:
        if "ci_segment" not in st.session_state:
            choose_cell()
        segment = st.radio(
            t("Segmen K-Means", "K-Means segment"),
            ["all", *data["segments"]],
            format_func=lambda v: t("Semua", "All") if v == "all" else v,
            horizontal=True,
            key="ci_segment",
            on_change=choose_cell,
        )
        grid = select_cells(data, None if segment == "all" else segment)
        totals = grid.sum()
        metric = st.radio(
            t("Isi sel", "Cell values"),
            ["customers", "cents"],
            format_func=lambda v: (
                t("Pelanggan", "Buyers")
                if v == "customers"
                else t("Pembayaran (R$)", "Payments (R$)")
            ),
            horizontal=True,
            key="ci_metric",
        )
        peak = max(1, grid[metric].max())
        selected = st.session_state.get("ci_selected")
        if selected is not None and not grid.loc[selected, "customers"]:
            selected = None
        styles = []
        for (r, m), row in grid.iterrows():
            strength = (row[metric] / peak) ** 0.5
            color = "#fff" if strength > 0.66 else "#102454"
            bg = f"color-mix(in srgb,#123bd5 {100 * strength:.3f}%,#eef4ff)"
            styles.append(f".st-key-ci_cell{r}{m} button{{--bg:{bg};--fg:{color}}}")
        st.html("<style>" + "".join(styles) + "</style>")
        with st.container(key="ci_grid", border=True):
            st.markdown(
                "**"
                + t(
                    "Hari sejak terakhir beli ↓  ·  Total belanja (R$) →",
                    "Days since purchase ↓  ·  Total spend (R$) →",
                )
                + "**"
            )
            for col, label in zip(st.columns(5), ["", *BRL], strict=True):
                axis(col, label)
            for r, days in enumerate(DAYS):
                cols = st.columns(5)
                axis(cols[0], days)
                for m, col in enumerate(cols[1:]):
                    cell = grid.loc[(r, m)]
                    active = selected == (r, m)
                    n = cell.customers
                    value = (
                        f"{n:,}" if metric == "customers" else compact(cell.cents / 100)
                    )
                    col.button(
                        ("✓ " if active else "") + (value if n else "—"),
                        key=f"ci_cell{r}{m}",
                        type="primary" if active else "secondary",
                        help=f"{days} {t('hari', 'days')} · R$ {BRL[m]} · {n:,} · {format_brl(cell.cents / 100)}",
                        disabled=not n,
                        width="stretch",
                        on_click=choose_cell,
                        args=(None if active else (r, m),),
                    )
            st.caption(
                t(
                    "Pilih sel untuk melihat rinciannya. Pilih lagi untuk kembali ke segmen.",
                    "Select a cell for details. Select it again to return to the segment.",
                )
            )
    with right, st.container(border=True, key="ci_detail"):
        values = grid.loc[selected] if selected is not None else totals
        n = int(values.customers)
        title = t("Semua pelanggan", "All customers") if segment == "all" else segment
        if selected is not None:
            r, m = selected
            title += f" · {DAYS[r]} {t('hari', 'days')} · R$ {BRL[m]}"
        st.markdown("##### " + title)
        summary(
            [
                (
                    t("Pelanggan", "Buyers"),
                    f"{n:,}",
                    (
                        f"{n / population.customers:.1%}"
                        if n / population.customers >= 0.001
                        else "<0.1%"
                    )
                    + t(" total", " overall"),
                ),
                (
                    t("Pesanan", "Orders"),
                    f"{values.orders / n:.2f}",
                    t("per orang", "per buyer"),
                ),
                (
                    t("Belanja", "Spend"),
                    compact(values.cents / 100 / n),
                    t("R$ / orang", "R$ / buyer"),
                ),
            ]
        )
        repeat = (values.twice + values.frequent) / n
        st.markdown(
            t(
                f"**{repeat:.1%} membeli lagi.** Rata-rata pembelian terakhir {values.days / n:.0f} hari sebelum tanggal acuan.",
                f"**{repeat:.1%} reordered.** Last purchase averaged {values.days / n:.0f} days before the reference date.",
            )
        )
        st.write(
            t("Total pembayaran", "Total payments")
            + " · **"
            + format_brl(values.cents / 100)
            + "**"
            + (
                " · <0.1%"
                if values.cents / population.cents < 0.001
                else f" · {values.cents / population.cents:.1%}"
            )
            + t(" dari total", " overall")
        )
        for label, count in zip(
            ["1", "2", "3+"], [values.once, values.twice, values.frequent], strict=True
        ):
            st.progress(
                float(count / n), text=f"{label}×  ·  {count:,}  ({count / n:.1%})"
            )
        st.caption(
            t(
                "Seluruh riwayat pesanan terkirim hingga ",
                "All delivered-order history as of ",
            )
            + data["reference"][:10]
            + t(
                ". Segmen bersifat deskriptif. Angka ini tidak memakai jendela 180 hari.",
                ". Descriptive groups. The 180-day window does not apply here.",
            )
        )
        if values.missing:
            st.caption(
                t(
                    f"{values.missing} pesanan tanpa nilai pembayaran tidak menambah total.",
                    f"{values.missing} orders with missing payment amounts add nothing to the total.",
                )
            )
        st.button(
            t("Atur ulang", "Reset"),
            key="ci_reset",
            on_click=reset_rfm,
            width="stretch",
        )


def pair_selected(i):
    st.session_state.ci_pair = i
    st.session_state.ci_reverse = False


def reset_pairs():
    pair_selected(0)
    st.session_state.ci_sort = "lift"


def baskets_view(data, t):
    pairs, n = data["pairs"], data["n"]
    st.markdown(
        "### "
        + t(
            "Kategori apa yang sering dibeli bersama?",
            "Which categories appear together?",
        )
    )
    st.caption(
        t(
            f"{len(pairs)} pasangan dari {n:,} keranjang dengan beberapa kategori yang dikenali. Pilih pasangan untuk membandingkan kedua arah.",
            f"{len(pairs)} pairs from {n:,} baskets with multiple known categories. Select a pair to compare both directions.",
        )
    )
    if "ci_sort" not in st.session_state or "ci_pair" not in st.session_state:
        pair_selected(0)
    active = st.session_state.ci_pair
    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        sort = st.radio(
            t("Urutkan batang", "Rank bars by"),
            ["lift", "both"],
            format_func=lambda k: (
                "Lift" if k == "lift" else t("Jumlah keranjang", "Baskets")
            ),
            horizontal=True,
            key="ci_sort",
        )
        peak = max(v[sort] for v in pairs)
        style = "".join(
            f".st-key-ci_pair{i} button{{--bar:{v[sort] / peak * 100:.2f}%}}"
            for i, v in enumerate(pairs)
        )
        st.html("<style>" + style + "</style>")
        with st.container(key="ci_rules", border=True):
            for i, v in sorted(enumerate(pairs), key=lambda item: -item[1][sort]):
                val = f"{v['lift']:.2f}×" if sort == "lift" else str(v["both"])
                title = (
                    f"{val}  ·  {format_category(v['x'])} + {format_category(v['y'])}"
                )
                st.button(
                    ("✓ " if active == i else "") + title,
                    key=f"ci_pair{i}",
                    type="primary" if active == i else "secondary",
                    on_click=pair_selected,
                    args=(i,),
                    width="stretch",
                )
    with right, st.container(border=True, key="ci_detail"):
        reverse = st.toggle(t("Balik arah", "Reverse direction"), key="ci_reverse")
        d = direction(pairs[active], n, reverse)
        x, y = format_category(d["x"]), format_category(d["y"])
        st.markdown(f"##### {x} → {y}")
        summary(
            [
                ("Support", f"{d['support']:.2%}", f"{d['both']} / {n}"),
                ("Confidence", f"{d['confidence']:.1%}", f"{d['both']} / {d['a']}"),
                ("Lift", f"{d['lift']:.2f}×", t("vs rata-rata", "vs baseline")),
            ]
        )
        st.markdown(
            t(
                f"Dari **{d['a']}** keranjang berisi {x}, **{d['both']}** juga berisi {y}.",
                f"Of **{d['a']}** baskets with {x}, **{d['both']}** also contain {y}.",
            )
        )
        st.progress(d["confidence"], text=f"{y} | {x}  ·  {d['confidence']:.1%}")
        st.progress(
            d["base"],
            text=f"{y} | "
            + t("semua keranjang terpilih", "all eligible baskets")
            + f"  ·  {d['base']:.1%}",
        )
        st.caption(
            t(
                f"Lift membandingkan kedua persentase tersebut. Saat arah dibalik, penyebut berubah menjadi {d['b']} keranjang. Jumlah pasangan dan lift tetap.",
                f"Lift compares these two percentages. Reversing uses {d['b']} baskets as the denominator. Pair count and lift stay fixed.",
            )
        )
        st.caption(
            t(
                "Kategori tunggal dikecualikan. Pasangan yang jarang muncul bisa memberi lift tinggi. Efek bundel perlu diuji terpisah.",
                "Single-category baskets are excluded. Rare pairs can have high lift. Bundle impact requires a separate experiment.",
            )
        )
        st.button(
            t("Atur ulang", "Reset"),
            on_click=reset_pairs,
            key="ci_reset_pairs",
            width="stretch",
        )


def render_customers(view, lang):
    def t(id_text, en_text):
        return id_text if lang == "id" else en_text

    data = json.loads(REPORT.read_text(encoding="utf-8"))
    st.html("<style>" + CSS + "</style>")
    if view == "rfm":
        rfm_view(data["rfm"], t)
    else:
        baskets_view(data["baskets"], t)
