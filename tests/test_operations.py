import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import operations as op
from checkout import ARTIFACT

DELIVERY = json.loads(op.REPORT.read_text())
BUYERS = json.loads(ARTIFACT.read_text())["report"]
COST = {"budget": 3000000, "contact": 50, "voucher": 1000, "margin": 4000}


def test_calendar_late_and_cutoff():
    date = pd.Timestamp
    raw = pd.DataFrame(
        {
            op.BUY: [date("2018-04-01")] * 4 + [op.CUTOFF],
            op.DUE: [date("2018-04-30")] * 3 + [op.CUTOFF, date("2018-05-09")],
            op.ARRIVE: [
                date("2018-04-30 23:59:59"),
                op.CUTOFF,
                pd.NaT,
                op.CUTOFF,
                date("2018-05-12"),
            ],
            "distance_km": 150,
            "n_items": 1,
            "total_freight": 25,
            op.STATE: "SP",
        }
    )
    train, test = op.delivery_split(raw)
    assert train.late.tolist() == [0, 1]
    assert train.promise_days.tolist() == [29, 29]
    assert test.index.tolist() == [4]
    assert test.late.tolist() == [1]


def test_reproduce_delivery():
    fresh = op.build()
    assert (fresh["train_n"], fresh["n"], fresh["late"]) == (65422, 25241, 1105)
    for key in ["metrics", "baseline"]:
        assert fresh[key] == pytest.approx(DELIVERY[key], abs=1e-6)
    for name, method in fresh["calibration"]["methods"].items():
        assert method == pytest.approx(
            DELIVERY["calibration"]["methods"][name], abs=1e-6
        )
    for key in ["months", "bands"]:
        groups = fresh[key]
        assert sum(row["n"] for row in groups) == fresh["n"]
        assert sum(row["late"] for row in groups) == fresh["late"]
        assert sum(row["prediction"] * row["n"] for row in groups) / fresh[
            "n"
        ] == pytest.approx(fresh["mean"])
        for group, saved in zip(groups, DELIVERY[key], strict=True):
            assert group == pytest.approx(saved, abs=1e-6)
    np.testing.assert_allclose(
        fresh["model"]["weights"], DELIVERY["model"]["weights"], atol=1e-5
    )


def test_only_checkout_inputs_affect_scores():
    sample = pd.DataFrame([[20, 450, 18, 1, "SP"]], columns=op.FIELDS)
    model = DELIVERY["model"]
    base = op.predict_delivery(sample, model)
    assert 0 < base[0] < 1
    np.testing.assert_equal(
        base,
        op.predict_delivery(
            sample.assign(
                late=True,
                review_score=1,
                delivery_duration_days=80,
                delivery_delay_days=60,
            ),
            model,
        ),
    )
    with pytest.raises(ValueError):
        op.predict_delivery(sample.assign(distance_km=np.nan), model)
    with pytest.raises(ValueError):
        op.predict_delivery(sample.assign(customer_state="XX"), model)


def test_campaign_rounding_and_cap():
    row = op.campaign(BUYERS, 2, **COST)
    assert (row["n"], row["hits"]) == (2238, 109)
    assert (row["cost"], row["reserve"], row["needed"]) == (220900, 2349900, 74)
    assert op.campaign(BUYERS, 2, **{**COST, "budget": 2349900})["within"]
    assert not op.campaign(BUYERS, 2, **{**COST, "budget": 2349899})["within"]
    for i in range(11):
        r = op.campaign(BUYERS, i, **COST)
        assert 0 <= r["cost"] <= r["reserve"]
        assert (r["needed"] - 1) * 3000 < r["cost"] <= r["needed"] * 3000


@pytest.mark.parametrize("margin", [0, 999, 1000, 1001])
def test_impossible_break_even(margin):
    row = op.campaign(BUYERS, 10, **{**COST, "margin": margin})
    assert not row["feasible"]


def test_zero_cost_and_no_contact():
    nobody = op.campaign(BUYERS, 0, **COST)
    assert nobody["needed"] == nobody["n"] == nobody["reserve"] == 0
    free = op.campaign(BUYERS, 10, 0, 0, 0, 0)
    assert free["within"] and free["feasible"] and free["needed"] == 0
    assert free["n"] == BUYERS["n"] and free["hits"] == BUYERS["hits"]


def test_interactive_scenarios():
    app = AppTest.from_file(str(op.ROOT / "app.py"), default_timeout=40).run()

    def click(key):
        app.button(key=key).click().run()
        assert not app.exception

    click("nav_campaign")
    click("op_bar10")
    assert app.session_state["op_count"] == 10
    app.number_input(key="cp_budget").set_value(0).run()
    click("cp_max")
    assert app.session_state["op_count"] == 0
    click("cp_reset")
    assert app.session_state["op_count"] == 2
    click("nav_delivery")
    click("op_bar4")
    app.radio(key="op_mode").set_value("months").run()
    assert app.session_state["op_group"] is None
    click("op_bar0")
    assert any("2018-05" in s.value for s in app.markdown)
    app.selectbox(key="dl_customer_state").select("RJ").run()
    assert app.session_state["op_group"] is None
    click("dl_reset")
    assert app.session_state["dl_customer_state"] == "SP"
    assert app.radio(key="op_mode").value == "bands"


def test_calibration_freeze():
    dates = [op.BUY, op.DUE, op.ARRIVE]
    source = pd.read_csv(op.SOURCE, parse_dates=dates, usecols=dates + op.FIELDS[1:])
    _, test = op.delivery_split(source)
    early, august, excluded = op.calibration_windows(test)
    assert (len(early), len(august), excluded) == (12526, 6323, 258)
    assert early[op.BUY].max() < pd.Timestamp("2018-07-01")
    assert early[op.DUE].max() < pd.Timestamp("2018-08-01") <= august[op.BUY].min()
    assert early.index.intersection(august.index).empty
    changed = test.copy()
    changed.loc[august.index, "late"] = 1 - changed.loc[august.index, "late"]
    replay = op.calibration_report(changed, DELIVERY["model"])
    assert replay["late"] != DELIVERY["calibration"]["late"]
    for key, v in replay["methods"].items():
        assert v["mean"] == pytest.approx(
            DELIVERY["calibration"]["methods"][key]["mean"]
        )


def test_calibration_controls():
    app = AppTest.from_file(
        str(op.ROOT / "deploy/streamlit_app.py"), default_timeout=40
    ).run()
    app.button(key="nav_delivery").click().run()
    app.radio(key="op_mode").set_value("calibration").run()
    for index, key in enumerate(["constant", "raw", "sigmoid", "binned"]):
        app.button(key=f"op_bar{index}").click().run()
        assert not app.exception
        expected = DELIVERY["calibration"]["methods"][key]["mean"]
        assert any(f"{expected:.2%}" in x.value for x in app.markdown)
    app.button(key="dl_reset").click().run()
    assert app.radio(key="op_mode").value == "bands"
