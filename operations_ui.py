"""Campaign cost scenarios and checkout-time delivery risk diagnostics."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from checkout import ARTIFACT
from olist_core import STATE_NAMES, format_brl
from operations import REPORT, campaign, predict_delivery

COST = {"budget": 30000, "contact": 0.5, "voucher": 10.0, "margin": 40.0}
ROUTE = {
    "customer_state": "SP",
    "promise_days": 20,
    "distance_km": 450,
    "total_freight": 18.0,
    "n_items": 1,
}


def init(prefix, defaults):
    for key, value in defaults.items():
        st.session_state[prefix + key] = value


def select_cost(i):
    st.session_state.op_count = i


def select_group(i=None):
    st.session_state.op_group = i


def reset_cost():
    init("cp_", COST)
    select_cost(2)


def reset_delivery():
    init("dl_", ROUTE)
    st.session_state.op_mode = "bands"
    select_group()


def legend(a, b):
    st.html(f'<div class="op-key"><span>{a}</span><span>{b}</span></div>')


def plot(bars, idx, callback, t, budget=None):
    """Paired bars on a shared zero-based scale with native keyboard buttons."""
    peak = max(max(a, b) for _, a, b, _ in bars) or 1
    rules = []
    if budget is not None and budget <= peak:
        rules.append(
            f".st-key-op_plot{{position:relative}} .st-key-op_plot:after{{content:'';position:absolute;left:0;right:0;bottom:{32 + 122 * budget / peak:.2f}px;border-top:2px dashed #132c52;pointer-events:none}}"
        )
    for i, (_, a, b, _) in enumerate(bars):
        rules.append(
            f".st-key-op_bar{i} button{{--left:{a * 122 / peak:.2f}px;--right:{b * 122 / peak:.2f}px}}"
        )
    st.html("<style>" + "".join(rules) + "</style>")
    with st.container(key="op_plot"):
        for i, (col, (name, _, __, tip)) in enumerate(
            zip(st.columns(len(bars)), bars, strict=True)
        ):
            col.button(
                ("✓ " if idx == i else "") + name,
                type="primary" if idx == i else "secondary",
                help=tip,
                width="stretch",
                key=f"op_bar{i}",
                on_click=callback,
                args=(i,),
            )
    if budget is not None and budget <= peak:
        st.caption(
            t(
                f"Garis putus-putus = anggaran {cash(budget)}. Pilih batang untuk melihat biaya.",
                f"Dashed line = {cash(budget)} budget. Select a bar for costs.",
            )
        )
        return
    st.caption(
        t(
            "Pilih batang untuk memeriksa angkanya.",
            "Select a bar to inspect its values.",
        )
    )


def stats(items):
    st.html(
        '<div class="op-stats">'
        + "".join(
            f"<div><span>{name}</span><strong>{value}</strong></div>"
            for name, value in items
        )
        + "</div>"
    )


def cash(cents):
    return format_brl(cents / 100)


def campaign_view(t):
    report = json.loads(ARTIFACT.read_text(encoding="utf-8"))["report"]
    if "cp_budget" not in st.session_state:
        reset_cost()
    panel, controls = st.columns([1.8, 1], gap="medium")
    with controls, st.container(key="op_inputs", border=True):
        st.markdown("##### " + t("Asumsi kampanye", "Campaign assumptions"))
        st.number_input(
            t("Anggaran", "Budget") + " (R$)", 0, 10000000, step=1000, key="cp_budget"
        )
        st.number_input(
            t("Biaya per kontak", "Cost per contact") + " (R$)",
            0.0,
            1000.0,
            step=0.1,
            key="cp_contact",
        )
        st.number_input(
            t("Voucher per pembelian", "Voucher per purchase") + " (R$)",
            0.0,
            1000.0,
            step=1.0,
            key="cp_voucher",
        )
        st.number_input(
            t("Margin sebelum voucher", "Margin before voucher") + " (R$)",
            0.0,
            5000.0,
            step=1.0,
            key="cp_margin",
        )
        st.button(
            t("Atur ulang", "Reset"),
            key="cp_reset",
            on_click=reset_cost,
            width="stretch",
        )
        st.caption(
            t(
                "Simulasi saja. Tidak ada pesan atau voucher yang dikirim.",
                "Simulation only. No messages or vouchers are sent.",
            )
        )
    costs = {k: round(st.session_state["cp_" + k] * 100) for k in COST}
    rows = [campaign(report, i, **costs) for i in range(len(report["deciles"]) + 1)]
    k = st.session_state.op_count
    row = rows[k]
    max_k = max(i for i, r in enumerate(rows) if r["within"])
    with panel, st.container(key="op_main", border=True):
        st.markdown(
            "### " + t("Berapa biaya menghubungi pembeli?", "What does outreach cost?")
        )
        st.caption(
            t(
                "Cakupan kumulatif dari skor checkout tertinggi · % pelanggan uji",
                "Cumulative coverage from the highest checkout scores · % of test buyers",
            )
        )
        legend(
            t("Biaya tanpa tambahan pesanan", "Cost with no extra orders"),
            t("Cadangan maksimum", "Maximum reserve"),
        )
        plot(
            [
                (
                    str(i * 10),
                    r["cost"],
                    r["reserve"],
                    f"{i * 10}% · {cash(r['cost'])} / {cash(r['reserve'])}",
                )
                for i, r in enumerate(rows)
            ],
            k,
            select_cost,
            t,
            budget=costs["budget"],
        )
        stats(
            [
                (t("Kontak", "Contacts"), f"{row['n']:,}"),
                (t("Biaya dasar", "Base cost"), cash(row["cost"])),
                (t("Cadangan", "Reserve"), cash(row["reserve"])),
            ]
        )
        message = (
            t("Sisa anggaran", "Budget remaining")
            if row["within"]
            else t("Kurang dana", "Budget shortfall")
        )
        st.markdown(f"**{message} · {cash(abs(row['remaining']))}**")
        if k == 0:
            st.write(
                t(
                    "Tidak ada kontak. Tidak ada biaya atau voucher.",
                    "No outreach. No costs or vouchers.",
                )
            )
        elif not row["feasible"]:
            st.write(
                t(
                    "Titik impas tidak tercapai dengan margin dan jumlah pelanggan ini.",
                    "Break-even is unreachable at this margin and audience size.",
                )
            )
        else:
            needed = row["needed"]
            st.write(
                t(
                    f"Perlu **{needed:,} pembeli ulang tambahan** untuk impas. Sebanyak {row['hits']:,} dari {row['n']:,} pelanggan sudah membeli lagi dalam data historis.",
                    f"Break-even needs **{needed:,} extra repeat buyers**. Historically, {row['hits']:,} of {row['n']:,} buyers returned.",
                )
            )
        st.button(
            t(
                f"Pilih cakupan maksimum sesuai anggaran · {max_k * 10}%",
                f"Use maximum coverage within budget · {max_k * 10}%",
            ),
            on_click=select_cost,
            args=(max_k,),
            width="stretch",
            key="cp_max",
        )
    with st.expander(
        t("Cara membaca biaya dan titik impas", "Cost and break-even assumptions")
    ):
        st.write(
            t(
                "Biaya dasar mencakup biaya kontak dan satu voucher untuk setiap pembeli ulang historis. Cadangan maksimum mengasumsikan semua penerima menukarkan satu voucher. Batas cakupan memakai cadangan ini dalam langkah 10%.",
                "Base cost includes outreach and one voucher per historical repeat buyer. Maximum reserve assumes every recipient redeems one voucher. The budget limits coverage in 10% steps using this reserve.",
            )
        )
        st.write(
            t(
                "Setiap pembeli tambahan memberi satu margin dikurangi nilai voucher. Titik impas membagi biaya dasar dengan nilai tersebut dan membulatkan ke atas. Data ini tidak mengukur efek kampanye. Gunakan eksperimen acak untuk mengujinya.",
                "Each extra buyer contributes one margin less the voucher. Break-even divides base cost by that contribution and rounds up. Campaign effects require a randomized experiment.",
            )
        )


def calibration_view(data, t):
    result = data["calibration"]
    measures = result["methods"]
    methods = ["constant", "raw", "sigmoid", "binned"]
    names = t(
        ["Acuan", "Mentah", "Sigmoid", "5 grup"],
        ["Baseline", "Raw", "Sigmoid", "5 bins"],
    )
    idx = st.session_state.op_group
    if idx is None or idx >= len(methods):
        idx = 3
    actual = result["late"] / result["n"]
    st.caption(
        t(
            f"Agustus 2018 · {result['late']:,} dari {result['n']:,} pesanan terlambat. Perbandingan ini tidak mengubah skor rute.",
            f"August 2018 · {result['late']:,} of {result['n']:,} orders were late. This comparison leaves the route score unchanged.",
        )
    )
    legend(
        t("Rata-rata estimasi", "Mean estimate"), t("Terlambat aktual", "Observed late")
    )
    plot(
        [
            (
                name,
                measures[key]["mean"],
                actual,
                f"{measures[key]['mean']:.2%} / {actual:.2%}",
            )
            for name, key in zip(names, methods, strict=True)
        ],
        idx,
        select_group,
        t,
    )
    metric = measures[methods[idx]]
    gap = metric["mean"] - actual
    st.markdown(
        t(
            f"**{names[idx]}** · Estimasi {metric['mean']:.2%}, aktual {actual:.2%}. Selisih **{gap * 100:+.2f} poin persentase**.",
            f"**{names[idx]}** · Estimated {metric['mean']:.2%}, observed {actual:.2%}. Gap **{gap * 100:+.2f} percentage points**.",
        )
    )
    stats(
        [
            ("Brier ↓", f"{metric['brier']:.5f}"),
            ("ROC-AUC ↑", f"{metric['auc']:.3f}"),
            ("Avg precision ↑", f"{metric['ap']:.3f}"),
        ]
    )
    delta = metric["brier"] - measures["constant"]["brier"]
    st.caption(
        t(
            f"Selisih Brier dari acuan {delta:+.5f}. Lebih rendah berarti galat probabilitas lebih kecil. Lima grup menyamakan skor di dalam grup sehingga detail peringkat berkurang.",
            f"Brier difference from baseline {delta:+.5f}. Lower is better. Five bins assign equal scores within each group, reducing ranking detail.",
        )
    )
    st.caption(
        t(
            f"Kalibrasi pada {result['fit_n']:,} pesanan Mei–Juni yang jatuh tempo sebelum Agustus. Juli menjadi jeda pengamatan. Hasil satu bulan ini bersifat eksploratif.",
            f"Calibration uses {result['fit_n']:,} May–June orders due before August. July allows follow-up. This one-month comparison is exploratory.",
        )
    )


def delivery_view(t):
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    model = data["model"]
    if "dl_customer_state" not in st.session_state:
        reset_delivery()
    panel, controls = st.columns([1.8, 1], gap="medium")
    with controls, st.container(key="op_inputs", border=True):
        st.markdown("##### " + t("Rute pengiriman", "Delivery route"))
        st.selectbox(
            t("Tujuan", "Destination"),
            model["states"],
            key="dl_customer_state",
            format_func=lambda s: f"{s} · {STATE_NAMES.get(s, s)}",
            on_change=select_group,
        )
        st.slider(
            t("Janji tiba sejak checkout (hari)", "Promised lead time (days)"),
            3,
            90,
            key="dl_promise_days",
            on_change=select_group,
        )
        st.number_input(
            t("Jarak rata-rata ke penjual", "Mean seller distance") + " (km)",
            0,
            9000,
            step=50,
            key="dl_distance_km",
            on_change=select_group,
        )
        st.number_input(
            t("Ongkir", "Freight") + " (R$)",
            0.0,
            2000.0,
            step=1.0,
            key="dl_total_freight",
            on_change=select_group,
        )
        st.number_input(
            t("Jumlah barang", "Items"), 1, 21, key="dl_n_items", on_change=select_group
        )
        st.button(
            t("Atur ulang", "Reset"),
            key="dl_reset",
            on_click=reset_delivery,
            width="stretch",
        )
        st.caption(
            t(
                "Terlambat jika tiba setelah tanggal janji. Tiba pada tanggal janji tetap tepat waktu.",
                "Late means arriving after the promised calendar date. Same-day arrivals count as on time.",
            )
        )
    x = pd.DataFrame([{k: st.session_state["dl_" + k] for k in ROUTE}])
    p = predict_delivery(x, model)[0]
    bands = data["bands"]
    rank = next((i for i, g in enumerate(bands) if p <= g["high"]), len(bands) - 1)
    historical = bands[rank]
    with panel, st.container(key="op_main", border=True):
        st.markdown(
            "### "
            + t("Seberapa sering pesanan terlambat?", "How often were orders late?")
        )
        stats(
            [
                (t("Kelompok risiko", "Risk group"), f"Q{rank + 1} / 5"),
                (
                    t("Aktual di kelompok", "Observed in group"),
                    f"{historical['late'] / historical['n']:.2%}",
                ),
                (
                    t("Aktual di data uji", "Holdout rate"),
                    f"{data['late'] / data['n']:.2%}",
                ),
            ]
        )
        if p < bands[0]["low"] or p > bands[-1]["high"]:
            st.warning(
                t(
                    "Skor di luar rentang uji. Kelompok terdekat hanya sebagai acuan.",
                    "Score outside the test range. The closest group is for reference only.",
                )
            )
        st.caption(
            t(
                f"Skor mentah pesanan {p:.3f}. Q5 memiliki skor tertinggi. Selisih rata-rata skor dari tingkat aktual {(data['mean'] - data['late'] / data['n']) * 100:+.2f} poin persentase. Gunakan untuk melihat peringkat saja.",
                f"Raw order score {p:.3f}. Q5 has the highest scores. Mean score minus observed rate is {(data['mean'] - data['late'] / data['n']) * 100:+.2f} percentage points. Use ranks only.",
            )
        )
        mode = st.radio(
            t("Bandingkan", "Compare"),
            ["bands", "months", "calibration"],
            format_func=lambda v: (
                t("Kelompok risiko", "Risk groups")
                if v == "bands"
                else t("Bulan pembelian", "Purchase month")
                if v == "months"
                else t("Kalibrasi", "Calibration")
            ),
            horizontal=True,
            key="op_mode",
            on_change=select_group,
        )
        if mode == "calibration":
            calibration_view(data, t)
        else:
            groups = data[mode]
            idx = st.session_state.op_group
            if idx is None:
                idx = rank if mode == "bands" else len(groups) - 1
            names = (
                [f"Q{i + 1}" for i in range(len(groups))]
                if mode == "bands"
                else [g["month"][5:] + "/" + g["month"][2:4] for g in groups]
            )
            legend(
                t("Rata-rata skor", "Mean score"),
                t("Terlambat aktual", "Observed late"),
            )
            plot(
                [
                    (
                        names[i],
                        g["prediction"],
                        g["late"] / g["n"],
                        f"{g['prediction']:.2%} / {g['late'] / g['n']:.2%}",
                    )
                    for i, g in enumerate(groups)
                ],
                idx,
                select_group,
                t,
            )
            g = groups[idx]
            label = names[idx] if mode == "bands" else g["month"]
            st.markdown(
                t(
                    f"**{label}** · {g['late']:,} dari {g['n']:,} pesanan terlambat (**{g['late'] / g['n']:.2%}**). Rata-rata skor **{g['prediction']:.2%}**.",
                    f"**{label}** · {g['late']:,} of {g['n']:,} orders were late (**{g['late'] / g['n']:.2%}**). Mean score **{g['prediction']:.2%}**.",
                )
            )
            if mode == "bands" and idx != rank:
                st.button(
                    t("Kembali ke pesanan", "Back to order") + f" · Q{rank + 1}",
                    key="dl_back",
                    on_click=select_group,
                )
    with st.expander(
        t("Evaluasi pengiriman · Mei–Agustus", "Delivery evaluation · May–August")
    ):
        st.write(
            t(
                f"Regresi logistik · {data['train_n']:,} pesanan latih dengan tanggal janji sebelum Mei 2018. Uji pada {data['n']:,} pesanan dari {data['start']} hingga {data['end']}.",
                f"Logistic regression · {data['train_n']:,} training orders due before May 2018. Tested on {data['n']:,} purchases from {data['start']} to {data['end']}.",
            )
        )
        scores = pd.DataFrame(
            [data["baseline"], data["metrics"]],
            index=[t("Rata-rata latih", "Training mean"), t("Model", "Model")],
        )
        scores.columns = ["ROC-AUC ↑", "Avg precision ↑", "Brier ↓"]
        st.dataframe(scores.round(5), width="stretch")
        st.caption(
            t(
                "Brier yang lebih kecil menandakan kesalahan probabilitas lebih rendah. Grafik memakai kelompok uji tetap. Data terbatas pada pesanan terkirim dengan tanggal dan jarak lengkap.",
                "Lower Brier indicates smaller probability errors. Charts use fixed holdout groups. Only delivered orders with complete dates and distance are included.",
            )
        )


def render_operations(view, lang):
    def t(id_text, en_text):
        return id_text if lang == "id" else en_text

    if view == "delivery":
        delivery_view(t)
    else:
        campaign_view(t)
