# Olist Seller Analytics

[![Tests and cloud smoke test](https://github.com/kavinhibrizy/olist-customer-analytics/actions/workflows/checkout.yml/badge.svg?branch=main)](https://github.com/kavinhibrizy/olist-customer-analytics/actions/workflows/checkout.yml)

[**Open the live dashboard**](https://kavin-olist-analytics.streamlit.app/) · [Run locally](#run-the-app) · [Analysis and methods](ANALYSIS.md) · [Notebook](01_olist_integrated_data_mining.ipynb) · [Data source](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

**Which orders are likely to arrive late, and what would a retention offer need to achieve to pay for itself?** This bilingual Streamlit app explores both questions using 96,478 delivered orders from 93,358 Olist customers in Brazil, spanning 2016–2018.

## Findings that change the decision

| Question | Evidence | Decision |
|---|---|---|
| Which orders merit a delivery review? | In 25,241 later orders, 9.89% of the highest-scoring fifth arrived late, compared with 0.91% of the lowest fifth. | Use the model to explore relative risk. It overestimated the overall late rate by 7.11 percentage points. |
| Can we predict repeat purchases at checkout? | 376 of 11,182 first-time buyers returned within 180 days. Checkout ROC-AUC was 0.590 and average precision was 0.0468. | Treat ranking as weak. Test incentives with a randomized control group before spending. |
| How much would a voucher campaign need to change behavior? | At the default 20% coverage, the scenario reaches 2,238 buyers. At R$ 0.50 per contact, a R$ 10 voucher and R$ 40 pre-voucher margin, break-even needs 74 extra buyers. | Use this as a test threshold. The data contains no measured campaign effect. |

## Explore the app

The interface opens in Indonesian. Select **EN** in the header for English.

1. **Delivery → Calibration** compares raw scores, a constant baseline, sigmoid calibration and five score bins on August purchases. Select a bar to inspect Brier loss, ROC-AUC and average precision. Five bins reduced probability error but lost ranking detail.
2. **Checkout → Campaigns** lets you compare order scenarios and inspect cumulative campaign costs. Set a budget and find the largest coverage level that reserves a voucher for every recipient.
3. **RFM segments → Baskets** lets you drill into a customer segment and explore product associations separately. Reverse the perfumery and health & beauty pair to see confidence change from 44.0% to 15.9% while lift stays at 4.61×.
4. **Analytics, After delivery and Past orders** preserve the notebook's historical models, feature contributions and batch scoring. These views use information that becomes available after checkout.

## Run the app

Use Python 3.12 from the repository root. The included model files and summary tables support the demo without rerunning the notebook.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell uses .venv\\Scripts\\Activate.ps1
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/streamlit_app.py
```

For Streamlit Community Cloud, select `kavinhibrizy/olist-customer-analytics`, branch `main`, entry point `deploy/streamlit_app.py` and Python 3.12. The deployment uses the three historical scikit-learn models. The optional TensorFlow model is available through the [full notebook setup](ANALYSIS.md#4-quick-start).

## Engineering and reproducibility

| Component | Where to look |
|---|---|
| Purchase-time features, mature labels and five-fold sigmoid calibration | [checkout.py](checkout.py) · [Model report](checkout_model.json) |
| Chronological delivery evaluation, probability calibration and budget arithmetic | [operations.py](operations.py) · [Delivery report](delivery_model.json) |
| K-Means segmentation and Apriori support checks | [customer_insights.py](customer_insights.py) · [Aggregated results](customer_insights.json) |
| Regression tests, artifact rebuilds and all eight cloud views | [Tests](tests) · [GitHub Actions](.github/workflows/checkout.yml) |

The delivery calibration comparison uses a previously reviewed month. The marketplace includes only delivered orders in the analytical sample. Results are historical and need validation on a new cohort. See the [technical report](ANALYSIS.md#delivery-calibration-on-later-purchases) for the evaluation windows, assumptions and limitations.
