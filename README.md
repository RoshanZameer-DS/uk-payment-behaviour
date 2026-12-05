# UK Payment Behaviour: Who Pays Late, and Is It Worth Taking Cash Now?

**Live app:** [https://uk-payment-behaviour.streamlit.app/](https://uk-payment-behaviour.streamlit.app/) (set your own assumptions and watch the decision change).

Large UK companies must publish how long they take to pay their suppliers. This project uses that open data to answer a treasury question: **given what a buyer did last half-year, should a supplier wait for the money or take cash now at a fee?**

It forecasts each buyer's next half-year "average days to pay", then prices the wait-or-take-cash decision against an assumed fee and cost of funds, and tests everything on a later time period than the model was trained on.

## What the data is (and is not)

- **Source:** UK Payment Practices Reports, UK Department for Business and Trade, official export at https://check-payment-practices.service.gov.uk/export/csv/ . *Contains public sector information licensed under the Open Government Licence v3.0. (c) Crown copyright.*
- 117,165 rows in the file I used (live export, downloaded 2026-12-04), one row per company per six-month reporting period, 2017 to 2026. Rows are companies and legal entities. The official file's free-text columns (payment terms, dispute-resolution process and similar) also contain e-mail addresses, phone numbers and names of individuals, so the Kaggle copy of this data has those columns removed. This repo does not include the data, and the analysis uses none of the free text except whether a payment-terms-change note exists.
- Figures are **self-reported company-level averages**, not invoices. A supplier's own invoice can pay earlier or later than the buyer's average. The data has no company size, sector or supplier information.
- The file contains entry errors (for example an "average time to pay" of 4.3 million days). Every row I dropped is counted in `results/results.json` under `cleaning` (117,165 rows in, 106,347 clean filings from 9,609 companies).
- I do not name individual companies anywhere in this project: the numbers are self-reported and I did not verify any of them.

## Method

- **Forecast pairs:** previous filing to the next filing of the same company, about six months apart (94,623 pairs).
- **Time split, no peeking:** train on pairs whose target period ended on or before 31 Mar 2024 (66,525 pairs); test on target periods ending 2025 and 2026 (18,523 pairs, 6,164 companies). Model settings were fixed before looking at the test results.
- **Forecasters:** "same as last filing", "average of the last two", ridge regression, gradient boosting, and a no-information baseline.
- **Pricing layer (assumptions, not data):** an invoice of 100 can be collected from the buyer after its days to pay, costing `10% a year x days / 365` in funding; or cash can be taken now for a `1%` fee. Break-even is 36.5 days. Take cash now when the forecast is above it.

## Results (test period 2025 to 2026)

| Forecaster | Mean absolute error (days) | R squared |
|---|---|---|
| no information (train mean) | 13.8 | -0.01 |
| ridge regression | 4.74 | 0.72 |
| same as last filing | 4.45 | 0.68 |
| average of last two filings | 4.46 | 0.73 |
| gradient boosting | **4.26** | 0.74 |

- **Last time is most of the story.** The previous filing's days to pay explains almost all of the signal (correlation 0.84). Gradient boosting beats "same as last time" by only about 0.19 days (95% interval 0.13 to 0.26 days, bootstrapped by company), which is statistically real but tiny. Terms, e-invoicing, supply-chain finance and payment-code membership add almost nothing once last time is known.
- **The decision value comes from reading the buyer's report, not from the model.** At the assumed 1% fee and 10% cost of funds, a forecast-based rule costs 0.80 per 100 of invoice, against 0.94 for always waiting and 1.00 for always taking cash. That is about 0.14 per 100, roughly 1,430 per 1,000,000 invoiced a year. Using gradient boosting instead of "same as last filing" saves a further 0.0004 per 100, which is nothing.
- **The saving is fragile.** It depends on where the break-even lands relative to where buyers cluster (many pay near 30 or 60 days). The sensitivity grid in `results/decision.png` runs from about 0 to 0.29 per 100 across plausible fees and costs of funds.
- **Rough picture of the population (latest filers, 6,179 companies):** median 31 days; 52% average more than 30 days; 22% more than 45; 48% report more than 5% of invoices paid after 60 days.

## What this does not show

- No invoice-level accuracy and nothing about SAP clearing: it works on averages.
- The "oracle" in the decision chart knows the buyer's real *average*, so it ignores noise on a single invoice. Real savings would be lower.
- The fee and cost of funds are assumptions. Change them in `src/run_analysis.py`.
- Averages by large companies that file reports are not the behaviour of the whole market.

## Reproduce

```
pip install -r requirements.txt
python src/download_data.py
python src/run_analysis.py
```

Outputs go to `results/`: `results.json`, `forecast.png`, `decision.png`. Library versions affect the last decimals.

## On Kaggle

- Notebook (reads the cleaned copy of the data, same results): https://www.kaggle.com/code/roshanrz/uk-payment-behaviour-wait-or-take-cash-now . Its source is `kaggle/make_nb.py`, which writes `kaggle/uk-payment-behaviour.ipynb`.
- Dataset (free-text columns removed, 43 columns): https://www.kaggle.com/datasets/roshanrz/uk-payment-practices-reports-ogl-v3-0

## About this project

Built with AI assistance (Claude); I reviewed the code and own the decisions. One fix was made after a first run crashed (two free-text columns had parsed to empty); no assumption or result was changed afterwards.
