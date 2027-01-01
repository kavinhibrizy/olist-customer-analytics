"""Shared shell for all eight Olist views."""

from html import escape

import streamlit as st

from olist_i18n import LANG_OPTIONS, tr

CSS = """
.block-container{max-width:1336px;padding-top:1.25rem}
.stApp{background:#f3f6fc}
.st-key-masthead{background:radial-gradient(ellipse at 28% -30%,#224ec3,transparent 61%),#0a2051;
  color:white;border-radius:20px;padding:18px 24px;box-shadow:0 8px 20px #1632750d}
.st-key-masthead [data-testid="stHorizontalBlock"]{align-items:center;flex-wrap:nowrap!important;gap:12px!important}
.st-key-masthead [data-testid="stColumn"]{min-width:0!important}
.st-key-masthead [data-testid="stColumn"]:last-child{flex:0 0 100px!important}
.st-key-masthead [data-testid="stColumn"]:first-child{flex:1 1 auto!important}
.st-key-masthead button{color:#ecf3ff!important;background:#193973!important;border-color:#6381b6!important}
.st-key-masthead button[aria-pressed="true"],.st-key-masthead button[aria-checked="true"],.st-key-masthead button[kind*="Active"]{
    color:#112952!important;background:white!important;border-color:white!important}
.ds-head,.ds-head>div,.ds-kpi{display:flex;align-items:center;gap:16px}
.ds-head{justify-content:space-between}
.ds-logo{font-size:34px;font-weight:800;letter-spacing:-2px;line-height:1.1;color:white}
.ds-logo i{color:#ff9f63;font-style:normal}
.ds-name{font-size:16px;line-height:1.25;font-weight:650;color:white;letter-spacing:-.35px}
.ds-head small,.ds-kpi small{display:block;font-size:11px;font-weight:400;line-height:1.5;color:#c5d6ff;letter-spacing:.1px}
.ds-kpi{gap:24px!important}
.ds-kpi b{font-size:19px;letter-spacing:-.5px;font-variant-numeric:tabular-nums;line-height:1.25;color:white}
.ds-route{width:115px;height:55px}
.st-key-co_navigation [data-testid="stHorizontalBlock"]{display:grid!important;grid-template-columns:repeat(8,minmax(0,1fr));gap:5px!important}
.st-key-co_navigation [data-testid="stColumn"]{min-width:0!important;width:100%!important}
.st-key-co_navigation{border-radius:14px;padding:5px;background:#e5ebf6}
.st-key-co_navigation button{min-height:42px!important;border:none!important;background:transparent!important;color:#394967!important;
   padding:4px 5px!important;border-radius:10px!important}
.st-key-co_navigation button p{font-size:14px;font-weight:550;white-space:normal;line-height:1.1}
.st-key-co_navigation button[kind="primary"]{background:white!important;color:#1239be!important;box-shadow:0 2px 6px #233f7220,inset 0 -3px #204ade}
.st-key-co_navigation button:hover{background:#ffffffad!important}
.st-key-co_navigation button:focus-visible,.st-key-op_plot button:focus-visible{outline:3px solid #ac4f1a!important;outline-offset:1px}
.st-key-co_form,.st-key-co_result,.st-key-ci_grid,.st-key-ci_detail,.st-key-ci_rules,.st-key-op_main,.st-key-op_inputs{
  background:#fff;border:1px solid #dce4f1!important;border-radius:18px!important;box-shadow:0 4px 14px #17347606}
.st-key-op_main h3,.st-key-op_inputs h5{padding:0;letter-spacing:-.025em;color:#112853}
[data-testid="stExpander"] details{background:white;border-color:#dbe4f3;border-radius:13px}
[data-testid="stNumberInputContainer"],[data-baseweb="select"]>div{border-radius:10px!important}
.op-key{display:flex;gap:20px;color:#425576;flex-wrap:wrap;font-size:13px}
.op-key span:before{content:"";display:inline-block;margin-right:6px;width:12px;height:12px;border-radius:3px;background:#1946dc}
.op-key span+span:before{background:repeating-linear-gradient(-45deg,#ef792e 0 4px,#ffac70 4px 7px)}
.op-stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));background:#eef4ff;border-radius:14px;padding:18px;gap:10px}
.op-stats span,.op-stats strong{display:block;color:#3b5277;font-size:13px}
.op-stats strong{color:#122d67;font-weight:700;font-size:clamp(18px,1.55vw,24px);letter-spacing:-.035em;line-height:1.25;overflow-wrap:anywhere}
.st-key-op_plot [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:4px!important}
.st-key-op_plot [data-testid="stColumn"]{min-width:0!important;flex:1 1 0%!important}
.st-key-op_plot button{height:169px!important;width:100%;padding:2px 0 5px!important;min-width:0!important;
    position:relative;align-items:end!important;justify-content:center!important;border-radius:10px!important}
.st-key-op_plot button p{font-size:13px;line-height:20px}
.st-key-op_plot button[kind="primary"]{color:#1137cb!important;border:2px solid #1845db!important;background:#edf4ff!important}
.st-key-op_plot button:before,.st-key-op_plot button:after{content:"";position:absolute;bottom:31px;border-radius:4px 4px 0 0;pointer-events:none;width:31%}
.st-key-op_plot button:before{left:16%;height:var(--left);background:#1946dc}
.st-key-op_plot button:after{right:16%;height:var(--right);background:repeating-linear-gradient(-45deg,#ef792e 0 4px,#ffac70 4px 7px)}
@media(max-width:1120px){
  .ds-route{display:none}
  .ds-kpi{gap:12px!important}.ds-kpi b{font-size:16px}
  .st-key-co_navigation [data-testid="stHorizontalBlock"]{grid-template-columns:repeat(4,minmax(0,1fr))}
}
@media(max-width:930px){
  .ds-head .ds-kpi{display:none}
  .op-stats{padding:12px;gap:6px}.op-stats strong{font-size:16px}
}
@media(max-width:640px){
  .block-container{padding:12px!important}
  .st-key-masthead{padding:14px;border-radius:15px}
  .ds-logo{font-size:26px}.ds-name{font-size:13px}.ds-head small{display:none}
  .ds-head>div{gap:10px}
  .st-key-co_navigation button p{font-size:11px;line-height:1.15}
  .st-key-co_navigation button{min-height:38px!important}
  .st-key-co_navigation [data-testid="stHorizontalBlock"]{gap:2px!important}
  .st-key-op_plot [data-testid="stHorizontalBlock"]{gap:2px!important}
  .st-key-op_plot button p{font-size:10px;white-space:normal;line-height:12px}
  .op-stats span{font-size:11px}.op-stats strong{font-size:15px}
  .op-key{gap:6px 12px;font-size:11px}
}
"""


def dashboard(kpis, tables):
    st.html("<style>" + CSS + "</style>")
    with st.container(key="masthead"):
        brand, switch = st.columns([9, 1])
        with switch:
            pick = st.segmented_control(
                "Language",
                ["id", "en"],
                format_func=LANG_OPTIONS.get,
                default="id",
                label_visibility="collapsed",
                key="lang_ctrl",
            )
        lang = pick or st.session_state["lang"]
        st.session_state["lang"] = lang
        with brand:
            lift = tables.get("lift_table")
            measures = []
            if kpis:
                measures = [
                    ("meta_orders", f"{kpis['orders']:,}"),
                    ("meta_buyers", f"{kpis['customers']:,}"),
                    ("meta_gmv", f"R$ {kpis['revenue_brl'] / 1e6:.2f}M"),
                ]
            if lift is not None and len(lift):
                measures.append(
                    (
                        "meta_base_rate",
                        f"{lift.repeaters.sum() / lift.customers.sum():.2%}",
                    )
                )
            cells = "".join(
                f"<b>{v}<small>{escape(tr(lang, k))}</small></b>" for k, v in measures
            )
            name = "Analitik penjual" if lang == "id" else "Seller analytics"
            note = (
                "Marketplace Brasil · 2016–2018"
                if lang == "id"
                else "Brazilian marketplace · 2016–2018"
            )
            st.html(f"""<div class="ds-head"><div><span class="ds-logo">olist<i>.</i></span>
                <span class="ds-name">{name}<small>{note}</small></span></div>
                <svg aria-hidden="true" class="ds-route" viewBox="0 0 122 54">
                <path d="M7 35 C42 -22 53 83 111 13" fill="none" stroke="#aacbff" stroke-width="2" stroke-dasharray="4 4"/>
                <circle cx="7" cy="35" r="5" fill="#cde1ff"/><circle cx="111" cy="13" r="6" fill="#ffa462"/>
                <path d="m52 20 14 7v15l-14 7-14-7V27Z" fill="#5a92ff" stroke="#e2efff" stroke-width="1.5"/>
                <path d="m38 27 14 7 14-7m-14 7v15" stroke="white" stroke-width="1.5" fill="none"/>
                </svg><div class="ds-kpi">{cells}</div></div>""")
    names = {
        "checkout": ("Checkout", "Checkout"),
        "rfm": ("Segmen RFM", "RFM segments"),
        "basket": ("Keranjang", "Baskets"),
        "campaign": ("Kampanye", "Campaigns"),
        "delivery": ("Pengiriman", "Delivery"),
        "analytics": ("Analitik", "Analytics"),
        "sim": ("Pascakirim", "After delivery"),
        "batch": ("CSV historis", "Past orders"),
    }
    with st.container(key="co_navigation"):
        for col, (view, labels) in zip(
            st.columns(len(names)), names.items(), strict=True
        ):
            col.button(
                labels[int(lang == "en")],
                key=f"nav_{view}",
                width="stretch",
                type="primary" if st.session_state["nav_view"] == view else "secondary",
                on_click=st.session_state.update,
                args=({"nav_view": view},),
            )
    return lang
