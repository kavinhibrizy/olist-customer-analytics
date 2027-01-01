"""The frozen benchmark must remain reproducible from the Olist table."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import checkout as c

CARD = json.loads(c.ARTIFACT.read_text())
MODEL = CARD["model"]


@pytest.fixture(scope="module")
def data():
    return c.read_orders()


@pytest.fixture(scope="module")
def split(data):
    return c.cohorts(data)


def test_snapshot(split):
    train, test = split
    assert train[c.TIME].max() + c.HORIZON <= c.CUTOFF < test[c.TIME].min()
    assert train[c.DELIVERED].max() <= c.CUTOFF
    assert set(train[c.CUSTOMER]).isdisjoint(test[c.CUSTOMER])
    assert (len(train), train.repeat.sum(), len(test), test.repeat.sum()) == (
        15601,
        502,
        11182,
        376,
    )
    assert (
        hashlib.sha256(c.SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == CARD["source_sha256"]
    )


def test_future_edits_do_not_change_fit(data, split):
    changed = data.copy()
    future = (data[c.TIME] > c.CUTOFF) | (data[c.DELIVERED] > c.CUTOFF)
    changed.loc[future, "main_category"] = "future-only"
    changed.loc[future, "total_price"] = 999999
    again, _ = c.cohorts(changed)
    pd.testing.assert_frame_equal(again, split[0])
    assert "future-only" not in MODEL["levels"]["main_category"]


def test_boundary_and_late_confirmation():
    t = c.CUTOFF - c.HORIZON
    pairs = [
        ("a", t, t),
        ("a", c.CUTOFF, c.CUTOFF),
        ("b", t, t),
        ("b", c.CUTOFF, c.CUTOFF + pd.Timedelta(days=1)),
        ("c", t + pd.Timedelta(seconds=1), t + pd.Timedelta(days=1)),
    ]
    orders = pd.DataFrame(pairs, columns=[c.CUSTOMER, c.TIME, c.DELIVERED])
    orders["order_id"] = range(len(orders))
    for key in c.FIELDS:
        orders[key] = 1
    train, _ = c.cohorts(orders)
    assert train.set_index(c.CUSTOMER).repeat.to_dict() == {"a": 1, "b": 0}


def test_holdout_card_and_inference(split):
    train, test = split
    result = c.evaluate(MODEL, train, test)
    assert result["metrics"]["calibrated"] == pytest.approx(
        CARD["report"]["metrics"]["calibrated"]
    )
    for row, expected in zip(result["deciles"], CARD["report"]["deciles"], strict=True):
        assert row == pytest.approx(expected)
    assert sum(row["hits"] for row in result["deciles"]) == result["hits"]
    preds = c.score(test, MODEL)
    assert np.all((preds >= 0) & (preds <= 1))
    altered = test.assign(
        review_score=1,
        delivery_duration_days=90,
        is_late_delivery=True,
        delivery_delay_days=20,
        repeat=0,
    )
    np.testing.assert_allclose(preds, c.score(altered, MODEL))
    assert c.score(test.iloc[:1][c.FIELDS], MODEL)[0] == pytest.approx(preds[0])


def test_training_rebuild(split):
    train, test = split
    rebuilt = c.fit(train)
    np.testing.assert_allclose(c.score(test, rebuilt), c.score(test, MODEL), atol=1e-5)


@pytest.mark.parametrize(
    "column,value",
    [
        ("total_price", 0),
        ("total_freight", -1),
        ("n_items", 1.5),
        ("payment_installments_max", np.inf),
        ("customer_state", " "),
    ],
)
def test_invalid_order(split, column, value):
    with pytest.raises(ValueError, match=column):
        c.score(split[1].iloc[:1].assign(**{column: value}), MODEL)


def test_missing_and_unseen_categories(split):
    sample = split[1].iloc[:1]
    with pytest.raises(ValueError, match="total_price"):
        c.score(sample.drop(columns="total_price"), MODEL)
    assert np.isfinite(c.score(sample.assign(main_category="new-item"), MODEL)).all()


def test_checkout_app():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(c.ROOT / "app.py"), default_timeout=40).run()
    assert not app.exception
    assert app.session_state["nav_view"] == "checkout"
    app.number_input(key="co_total_price").set_value(350.0).run()
    assert not app.exception
    for i in (0, 9):
        app.button(key=f"co_d{i}").click().run()
        assert app.session_state["co_index"] == i
        row = CARD["report"]["deciles"][i]
        assert any(
            f"D{i + 1} · {row['hits'] / row['n']:.2%}" in x.value for x in app.markdown
        )
    app.button(key="co_reset").click().run()
    assert app.session_state["co_index"] is None
    assert app.number_input(key="co_total_price").value == 120.0
    assert not app.exception
