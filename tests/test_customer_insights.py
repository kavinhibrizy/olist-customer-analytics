import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import customer_insights as ci

DATA = json.loads(ci.REPORT.read_text())
RFM = DATA["rfm"]
BASKETS = DATA["baskets"]


def test_rebuild_matches_published_artifact():
    assert ci.build() == DATA
    assert "customer_unique_id" not in ci.REPORT.read_text()


@pytest.mark.parametrize("segment", RFM["segments"])
def test_personas_match_notebook(segment):
    profiles = pd.read_csv(ci.TABLES / "cluster_profiles.csv").set_index("persona")
    p = profiles.loc[segment]
    g = ci.select_cells(RFM, segment)
    assert len(g) == 16
    assert (g.once + g.twice + g.frequent == g.customers).all()
    sums = g.sum()
    assert sums.customers == p.customers
    assert sums.days / sums.customers == pytest.approx(p.mean_recency)
    assert sums.orders / sums.customers == pytest.approx(p.mean_frequency)
    assert sums.cents / 100 == pytest.approx(p.total_revenue, abs=0.005)


def test_totals_and_grid_edges():
    grid = ci.select_cells(RFM)
    sums = grid.sum()
    assert (sums.customers, sums.orders, sums.missing) == (93358, 96478, 1)
    assert sums.cents == 1542246177
    assert sums.twice + sums.frequent == 2801
    assert grid.loc[(0, 0), "customers"] == 1139
    assert grid.loc[(3, 3), "customers"] == 11609


def test_direction_of_every_rule():
    raw = pd.read_csv(ci.TABLES / "association_rules.csv").set_index(
        ["antecedent", "consequent"]
    )
    assert BASKETS["n"] == 723
    assert 2 * len(BASKETS["pairs"]) == len(raw)
    for pair in BASKETS["pairs"]:
        for reverse in (True, False):
            d = ci.direction(pair, BASKETS["n"], reverse)
            row = raw.loc[(d["x"], d["y"])]
            assert d["support"] == pytest.approx(row.support)
            assert d["confidence"] == pytest.approx(row.confidence)
            assert d["lift"] == pytest.approx(row.lift)
            assert d["confidence"] / d["base"] == pytest.approx(d["lift"])


def test_no_ambiguous_denominators():
    raw = pd.read_csv(ci.TABLES / "association_rules.csv")
    for bound in [722, 1446]:
        with pytest.raises(ValueError, match="uniquely"):
            ci.basket_pairs(raw, bound)
    raw.loc[0, "confidence"] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        ci.basket_pairs(raw, 780)


def test_app_drill_down_and_reset():
    app = AppTest.from_file(str(ci.REPORT.parent / "app.py"), default_timeout=30).run()

    def click(key):
        app.button(key=key).click().run()
        assert not app.exception

    click("nav_rfm")
    click("ci_cell00")
    assert app.session_state["ci_selected"] == (0, 0)
    app.radio(key="ci_segment").set_value("Champions").run()
    assert app.session_state["ci_selected"] is None
    app.radio(key="ci_metric").set_value("cents").run()
    click("ci_reset")
    assert app.radio(key="ci_segment").value == "all"
    assert app.radio(key="ci_metric").value == "customers"
    click("nav_basket")
    app.toggle(key="ci_reverse").set_value(True).run()
    assert app.session_state["ci_reverse"]
    click("ci_pair2")
    assert app.session_state["ci_pair"] == 2 and not app.session_state["ci_reverse"]
    click("ci_reset_pairs")
    assert app.session_state["ci_pair"] == 0
