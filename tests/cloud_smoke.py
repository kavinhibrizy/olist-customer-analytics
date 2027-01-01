"""Run explicitly with the deployment dependencies and committed model files."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from olist_i18n import tr


def test_cloud_entrypoint_and_saved_models():
    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(
        str(root / "deploy/streamlit_app.py"), default_timeout=90
    ).run()
    assert not app.exception
    for view in [
        "rfm",
        "basket",
        "campaign",
        "delivery",
        "analytics",
        "sim",
        "batch",
        "checkout",
    ]:
        app.button(key="nav_" + view).click().run()
        assert not app.exception
        assert app.session_state["nav_view"] == view
        if view == "delivery":
            app.radio(key="op_mode").set_value("calibration").run()
            app.button(key="op_bar2").click().run()
            assert not app.exception
        if view == "sim":
            assert len(app.selectbox(key="ui_primary_model").options) >= 3
        if view == "batch":
            button = next(
                b for b in app.button if b.label == tr("id", "batch_btn_demo")
            )
            button.click().run()
            assert not app.exception
            assert len(app.session_state["batch_demo_df"]) == 25
            assert len(app.dataframe) > 0
