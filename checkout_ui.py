"""Bilingual first-order simulator and held-out reliability explorer."""

import inspect
import json
from io import BytesIO

import pandas as pd
import streamlit as st
from scipy.stats import binomtest

from checkout import ARTIFACT, CAT, FIELDS, inputs, score
from olist_core import STATE_NAMES, format_category
from olist_i18n import PAYMENT_LABELS_I18N

DEFAULTS = dict(zip(FIELDS, [120.0, 18.0, 1, 1, "SP", "credit_card", "health_beauty"]))


def reset():
    for name, value in DEFAULTS.items():
        st.session_state["co_" + name] = value
    st.session_state["co_index"] = None
    st.session_state["co_base"] = DEFAULTS.copy()
    st.session_state["co_version"] = st.session_state.get("co_version", 0) + 1


def select(index=None):
    st.session_state["co_index"] = index


def save():
    st.session_state["co_base"] = {k: st.session_state["co_" + k] for k in FIELDS}


def controls(model, t):
    if "co_total_price" not in st.session_state or "co_base" not in st.session_state:
        reset()
    with st.container(border=True, key="co_form"):
        st.markdown("##### " + t("Pesanan pertama", "First order"))
        for name, title, display in [
            ("main_category", t("Kategori", "Category"), format_category),
            (
                "customer_state",
                t("Tujuan", "Destination"),
                lambda v: f"{v} · {STATE_NAMES.get(v, v)}",
            ),
            (
                "payment_type_main",
                t("Pembayaran", "Payment"),
                PAYMENT_LABELS_I18N[t("id", "en")].get,
            ),
        ]:
            st.selectbox(
                title,
                model["levels"][name],
                format_func=display,
                key="co_" + name,
                on_change=select,
            )
        for pair in [
            [
                (
                    "total_price",
                    t("Harga barang", "Subtotal") + " (R$)",
                    0.01,
                    20000.0,
                    5.0,
                ),
                ("total_freight", t("Ongkir", "Freight") + " (R$)", 0.0, 3000.0, 1.0),
            ],
            [
                ("n_items", t("Jumlah barang", "Items"), 1, 30, 1),
                ("payment_installments_max", t("Cicilan", "Installments"), 1, 24, 1),
            ],
        ]:
            for col, (name, title, lo, hi, step) in zip(st.columns(2), pair):
                col.number_input(
                    title, lo, hi, step=step, key="co_" + name, on_change=select
                )
        save_col, reset_col = st.columns(2)
        save_col.button(
            t("Simpan acuan", "Set reference"), on_click=save, width="stretch"
        )
        reset_col.button(
            t("Atur ulang", "Reset"), key="co_reset", on_click=reset, width="stretch"
        )
    return pd.DataFrame([{k: st.session_state["co_" + k] for k in FIELDS}])


def chart(report, p, ref, t):
    bins = report["deciles"]
    rate = report["hits"] / report["n"]
    matching = next((i for i, b in enumerate(bins) if p >= b["low"]), len(bins) - 1)
    chosen = st.session_state.get("co_index")
    idx = matching if chosen is None else chosen
    b = bins[idx]
    obs = b["hits"] / b["n"]
    peak = max(max(v["mean"], v["hits"] / v["n"]) for v in bins)
    css = """
    .st-key-co_form,.st-key-co_result{background:#fff;border-radius:16px}
    .st-key-co_plot [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:5px!important}
    .st-key-co_plot [data-testid="stColumn"]{min-width:0!important;flex:1 1 0%!important}
    .st-key-co_plot button{height:168px!important;min-width:0!important;padding:0 0 5px!important;
      justify-content:center!important;align-items:end!important;position:relative;overflow:hidden}
    .st-key-co_plot button p{font-size:12px;white-space:nowrap;line-height:18px}
    .st-key-co_plot button:before,.st-key-co_plot button:after{position:absolute;content:"";bottom:31px;
      border-radius:4px 4px 0 0;width:34%;pointer-events:none}
    .st-key-co_plot button:before{left:13%;background:#163fde;height:var(--pred)}
    .st-key-co_plot button:after{right:13%;background:repeating-linear-gradient(-45deg,#eb772c 0 4px,#ff9f58 4px 7px);height:var(--obs)}
    .st-key-co_plot button[kind="primary"],.st-key-co_plot button[kind="primary"]:hover{
      background:#ebf2ff!important;color:#0c29d0!important;border:2px solid #0c29d0!important}
    .st-key-co_plot button:focus-visible{outline:3px solid #a64500!important}
    .co-score{background:#102454;color:white;border-radius:18px;padding:19px 23px;display:flex;
      gap:22px;flex-wrap:wrap;align-items:center;justify-content:space-between}
    .co-score strong{font-size:clamp(30px,3.2vw,45px);letter-spacing:-.045em;line-height:1.2}
    .co-score span{font-size:13px;display:block;color:#d3e3ff}
    .co-key{display:flex;gap:17px;flex-wrap:wrap;font-size:13px;color:#445575}
    .co-key b{display:inline-block;width:12px;height:12px;border-radius:2px;background:#163fde}
    .co-key b.alt{background:repeating-linear-gradient(-45deg,#eb772c 0 4px,#ff9f58 4px 7px)}
    @media(max-width:640px){
    .st-key-co_plot [data-testid="stHorizontalBlock"]{gap:2px!important}
    .st-key-co_plot button p{font-size:10px}
    .co-score{gap:6px;padding:14px}
    .co-score span{font-size:11px;max-width:90px;line-height:1.3;min-height:29px}
    .co-score strong{font-size:25px}
    .olist-subnote, .olist-meta-strip{display:none!important}
    .st-key-co_form [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:9px}
    .st-key-co_form [data-testid="stColumn"]{min-width:0!important;flex:1 1 0%!important}
    .block-container{padding:1rem!important}
    .st-key-co_navigation [data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:1fr 1fr;gap:6px}
    .st-key-co_navigation [data-testid="stColumn"]{min-width:0!important;width:100%!important}
    }
    """
    for i, v in enumerate(bins):
        css += f".st-key-co_d{i} button{{--pred:{v['mean'] / peak * 116:.2f}px;--obs:{v['hits'] / v['n'] / peak * 116:.2f}px}}"
    st.html(f"""<style>{css}</style>
    <div class="co-score">
    <div><span>{t("Estimasi beli ulang · 180 hari", "Repeat estimate · 180 days")}</span><strong>{p:.2%}</strong></div>
    <div><span>{t("Rata-rata uji", "Test average")}</span><strong>{rate:.2%}</strong></div>
    <div><span>{t("Desil pesanan", "Order decile")}</span><strong>D{matching + 1}</strong></div></div>""")
    st.caption(
        t(
            f"Acuan {ref:.2%} · Perubahan {(p - ref) * 100:+.2f} poin persentase. Ubah pesanan untuk membandingkan skenario.",
            f"Reference {ref:.2%} · Change {(p - ref) * 100:+.2f} percentage points. Edit the order to compare scenarios.",
        )
    )
    if p > bins[0]["high"] or p < bins[-1]["low"]:
        st.warning(
            t(
                "Estimasi di luar rentang data uji. Desil terdekat hanya pembanding.",
                "Estimate outside the holdout range. Nearest decile shown for context.",
            )
        )
    st.markdown(
        "##### "
        + t(
            "Seberapa dekat prediksi dengan hasil aktual?",
            "How close were estimates to outcomes?",
        )
    )
    st.html(f"""<div class="co-key"><span><b></b> {t("Prediksi", "Predicted")}</span>
        <span><b class="alt"></b> {t("Aktual", "Observed")}</span>
        <span>{t("Pilih desil · 1 tertinggi", "Select a decile · 1 is highest")}</span></div>""")
    with st.container(key="co_plot"):
        for i, (col, v) in enumerate(zip(st.columns(10), bins)):
            col.button(
                ("✓" if i == idx else "") + str(i + 1),
                help=f"D{i + 1} · {v['mean']:.2%} / {v['hits'] / v['n']:.2%}",
                type="primary" if i == idx else "secondary",
                width="stretch",
                key=f"co_d{i}",
                on_click=select,
                args=(i,),
            )
    if chosen is not None and chosen != matching:
        st.button(
            t("Kembali ke pesanan", "Back to order") + f" · D{matching + 1}",
            on_click=select,
        )
    group = bins[: idx + 1]
    hits = sum(v["hits"] for v in group)
    count = sum(v["n"] for v in group)
    st.markdown(
        t(
            f"**D{idx + 1} · {obs:.2%} aktual** &nbsp; {b['hits']} dari {b['n']:,} pelanggan membeli lagi. Prediksi rata-rata **{b['mean']:.2%}**.",
            f"**D{idx + 1} · {obs:.2%} observed** &nbsp; {b['hits']} of {b['n']:,} customers reordered. Mean prediction **{b['mean']:.2%}**.",
        )
    )
    ci = binomtest(b["hits"], b["n"]).proportion_ci(method="wilson")
    st.caption(
        t(
            f"Interval Wilson 95% untuk tingkat aktual D{idx + 1} · {ci.low:.2%} – {ci.high:.2%}",
            f"95% Wilson interval for the D{idx + 1} observed rate · {ci.low:.2%} – {ci.high:.2%}",
        )
    )
    st.caption(
        t(
            f"Top {(idx + 1) * 10}% mencakup {hits} dari {report['hits']} pembeli ulang ({hits / report['hits']:.1%}). Tingkat pembelian ulang {hits / count / rate:.2f}× rata-rata uji.",
            f"Top {(idx + 1) * 10}% contains {hits} of {report['hits']} repeaters ({hits / report['hits']:.1%}). Repeat rate is {hits / count / rate:.2f}× the holdout average.",
        )
    )
    st.caption(
        t(
            "Hanya pesanan terkirim. Sinyal lemah. Selisih antarkelompok tidak menunjukkan efek promo.",
            "Delivered orders only. Weak signal. Group differences cannot establish promotion effects.",
        )
    )


def batch(model, row, t):
    st.caption(
        t(
            "Satu baris per pesanan pertama. Hanya tujuh kolom contoh yang dibaca.",
            "One row per first order. Only the seven sample fields are used.",
        )
    )
    st.download_button(
        t("Contoh CSV", "Sample CSV"),
        row.to_csv(index=False),
        "checkout.csv",
        "text/csv",
    )
    file = st.file_uploader(
        "CSV · " + t("maks. 5 MB", "up to 5 MB"),
        type="csv",
        key=f"checkout_csv_{st.session_state['co_version']}",
    )
    if file is None:
        return
    if file.size > 5_000_000:
        st.error(t("Batas ukuran 5 MB.", "File limit is 5 MB."))
        return
    try:
        frame = pd.read_csv(BytesIO(file.getvalue()), usecols=lambda c: c in FIELDS)
        if frame.empty or len(frame) > 25000:
            raise ValueError("1–25,000")
        values = score(frame, model)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        st.error(
            t("Periksa format CSV dan kolom berikut", "Check CSV format and fields")
        )
        st.code(str(exc)[:160])
        return
    normalized = inputs(frame)
    unusual = [k for k in CAT if not normalized[k].isin(model["levels"][k]).all()]
    if unusual:
        st.warning(
            t(
                "Cek ejaan kategori. Nilai baru tidak memiliki koefisien khusus.",
                "Check category spelling. Unseen values have no fitted coefficient.",
            )
            + " "
            + ", ".join(unusual)
        )
    out = pd.DataFrame(
        {"row": range(1, len(frame) + 1), "repeat_180d_estimate": values.round(6)}
    )
    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button(
        t("Unduh estimasi", "Export estimates"),
        out.to_csv(index=False),
        "repeat_180d.csv",
        "text/csv",
    )


def render_checkout(lang):
    def t(id_text, en_text):
        return id_text if lang == "id" else en_text

    data = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    model, r = data["model"], data["report"]
    result, form = st.columns([1.75, 1], gap="medium")
    with form:
        row = controls(model, t)
    with result, st.container(border=True, key="co_result"):
        reference = pd.DataFrame([st.session_state["co_base"]])
        p, ref = score(pd.concat([row, reference], ignore_index=True), model)
        chart(r, p, ref, t)
    with st.expander(
        t("Evaluasi model dan pemisahan waktu", "Model evaluation and time split")
    ):
        st.write(
            t(
                f"{r['train_n']:,} pelanggan latih hingga {r['last_train'][:10]} · 180 hari pengamatan · {r['n']:,} pelanggan uji dari {r['start'][:10]} hingga {r['end'][:10]}.",
                f"{r['train_n']:,} training customers through {r['last_train'][:10]} · 180 days of follow-up · {r['n']:,} test customers from {r['start'][:10]} to {r['end'][:10]}.",
            )
        )
        scores = pd.DataFrame(r["metrics"]).T
        scores.index = [
            t("Rata-rata latih", "Training mean"),
            t("Skor berbobot", "Weighted score"),
            t("Terkalibrasi", "Calibrated"),
        ]
        scores.columns = [
            "ROC-AUC ↑",
            "Avg precision ↑",
            "Brier ↓",
            t("Rata-rata", "Mean"),
        ]
        st.dataframe(scores.round(5), width="stretch")
        st.caption(
            t(
                "Regresi logistik dengan kalibrasi sigmoid dari lima lipatan data latih. Brier lebih rendah berarti kesalahan probabilitas lebih kecil. Skor berbobot belum dikalibrasi.",
                "Logistic regression with five-fold sigmoid calibration on training data. Lower Brier means less probability error. Weighted scores are uncalibrated.",
            )
        )
    # Avoid creating temporary download URLs if the user immediately switches views.
    # Older Streamlit versions only support eagerly rendered expanders.
    options = (
        {"on_change": "rerun"}
        if "on_change" in inspect.signature(st.expander).parameters
        else {}
    )
    panel = st.expander(
        t("Prediksi checkout dari CSV", "Checkout estimates from CSV"), **options
    )
    if not options or panel.open:
        st.session_state["co_batch_loaded"] = True
    if st.session_state.get("co_batch_loaded"):
        with panel:
            batch(model, row, t)
