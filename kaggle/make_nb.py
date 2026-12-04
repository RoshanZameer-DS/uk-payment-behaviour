"""Builds kaggle/uk-payment-behaviour.ipynb (run: python kaggle/make_nb.py). No nbformat needed."""
import json, pathlib

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md("""
# UK Payment Behaviour: Forecast Days to Pay, Then Price the Cash Decision

**The question.** A supplier is owed money by a large UK buyer. It can wait, or take cash now at a fee (early-payment discount or factoring). Waiting is only worth it if the buyer pays soon. So: *how well can we forecast next half-year's days to pay, and does that forecast change the decision?*

**Data.** [UK Payment Practices Reports](https://www.kaggle.com/datasets/roshanrz/uk-payment-practices-reports-ogl-v3-0): half-yearly, self-reported company averages (not invoices). Free-text columns were removed from this Kaggle copy because they hold personal data.

Contains public sector information licensed under the Open Government Licence v3.0. Source: UK Department for Business and Trade, payment practices and performance reports. Unofficial copy, not endorsed by the Department.

**Method in one line.** Pair each filing with the same company's next filing, train on earlier pairs, test on later ones (no shuffling), compare against "same as last time", then put a price on the decision.

*Built with AI assistance (Claude). I review the code and own the decisions. Cost of funds and fee below are assumptions, not data.*
""")

code("""
import pathlib, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 7
rng = np.random.default_rng(SEED)
FEE = 0.010      # assumption: early-payment fee, 1% of invoice value, paid up front
RATE = 0.10      # assumption: supplier's annual cost of funds
TODAY = pd.Timestamp("2026-12-04")        # date of the data export
TRAIN_END = pd.Timestamp("2024-03-31")    # forecasts for periods ending on/before this train the model
TEST_START = pd.Timestamp("2025-01-01")   # forecasts for periods ending on/after this are the test set
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

NAME = "uk_payment_practices_structured.csv"
found = list(pathlib.Path("/kaggle/input").rglob(NAME)) or list(pathlib.Path(".").rglob(NAME))
path = os.environ.get("UKPP_CSV") or str(found[0])
raw = pd.read_csv(path, low_memory=False)
print(path, raw.shape)
""")

md("""
## 1. Clean the data (every drop is counted)
Self-reported averages contain entry errors (for example an average of millions of days). Each rule below removes rows and the count is printed, so nothing disappears silently.
""")

code("""
log = {"rows_in_file": len(raw)}
df = raw.rename(columns={
    "Company number": "co", "Average time to pay": "days",
    "% Invoices paid within 30 days": "p30", "% Invoices paid between 31 and 60 days": "p60",
    "% Invoices paid later than 60 days": "p60p", "% Invoices not paid within agreed terms": "late_terms",
    "% Invoices not paid due to dispute": "dispute",
    "Shortest (or only) standard payment period": "terms_min",
    "Longest standard payment period": "terms_max", "Maximum contractual payment period": "terms_cap",
    "E-Invoicing offered": "einv", "Supply-chain financing offered": "scf",
    "Participates in a payment code (flag)": "codes",
    "Payment terms changed (flag, text removed)": "terms_changed", "Policy Regime": "regime"})
df["start"] = pd.to_datetime(df["Start date"], errors="coerce")
df["end"] = pd.to_datetime(df["End date"], errors="coerce")
df["filed"] = pd.to_datetime(df["Filing date"], errors="coerce")
for c in ["days", "p30", "p60", "p60p", "late_terms", "dispute", "terms_min", "terms_max", "terms_cap"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
tf = {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}
for c in ["einv", "scf", "codes", "terms_changed"]:
    df[c] = df[c].map(tf)
df["regime"] = df["regime"].map({"Regime-1": 1, "Regime-2": 2, "Regime-3": 3})
df["period_days"] = (df["end"] - df["start"]).dt.days

def drop(mask, name):
    global df
    log[name] = int((~mask).sum()); df = df[mask].copy()

drop(df["end"].between("2017-01-01", TODAY) & df["start"].notna(), "dropped_bad_dates")
drop(df["period_days"].between(100, 400), "dropped_odd_period_length")
drop(df["co"].notna() & df["days"].notna(), "dropped_missing_company_or_days")
drop(df["days"].between(0, 365), "dropped_days_outside_0_365_entry_errors")
drop(df[["p30", "p60", "p60p"]].sum(axis=1).between(97, 103), "dropped_buckets_not_summing_to_100")
df = df.sort_values(["co", "end", "filed"])
log["dropped_duplicate_company_period_kept_latest_filing"] = int(df.duplicated(["co", "end"], keep="last").sum())
df = df.drop_duplicates(["co", "end"], keep="last").reset_index(drop=True)
log["clean_filings"] = len(df); log["companies"] = int(df["co"].nunique())
print(pd.Series(log).to_string())
""")

md("""
## 2. Build forecasting pairs: previous filing → next filing
Only pairs about six months apart are kept (120 to 260 days). Features come only from the *previous* filing, so the model never sees the outcome it predicts. Split by time: train on targets up to March 2024, test on targets from 2025.
""")

code("""
g = df.groupby("co")
for k in ["end", "days"]:
    df[f"prev_{k}"] = g[k].shift(1); df[f"prev2_{k}"] = g[k].shift(2)
df["gap"] = (df["end"] - df["prev_end"]).dt.days
df["gap2"] = (df["prev_end"] - df["prev2_end"]).dt.days
df["n_prior"] = g.cumcount()
feat_prev = ["days", "p30", "p60", "p60p", "late_terms", "dispute", "terms_min", "terms_max",
             "terms_cap", "einv", "scf", "codes", "terms_changed", "period_days", "regime"]
prev = g[feat_prev].shift(1).add_prefix("prev_")
pairs = pd.concat([df[["co", "end", "days", "gap", "gap2", "prev2_days", "n_prior"]], prev], axis=1)
pairs = pairs[pairs["prev_days"].notna() & pairs["gap"].between(120, 260)].copy()
pairs.loc[~pairs["gap2"].between(120, 260), "prev2_days"] = np.nan
X_cols = [c for c in pairs.columns if c.startswith("prev_")] + ["gap", "n_prior"]
train, test = pairs[pairs["end"] <= TRAIN_END], pairs[pairs["end"] >= TEST_START].copy()
y_tr, y_te = train["days"].to_numpy(), test["days"].to_numpy()
print(f"pairs {len(pairs):,} | train {len(train):,} | test {len(test):,} ({test['co'].nunique():,} companies)")
""")

md("""
## 3. Forecasters: simple baselines first
The honest baseline is **"same as last filing"**. A model only earns its place if it beats that.
""")

code("""
preds = {}
preds["same as last filing"] = test["prev_days"].to_numpy()
preds["average of last two filings"] = np.where(test["prev2_days"].notna(),
    (test["prev_days"] + test["prev2_days"]) / 2, test["prev_days"]).astype(float)
ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)).fit(train[X_cols], y_tr)
preds["ridge regression"] = ridge.predict(test[X_cols])
hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                    max_leaf_nodes=15, min_samples_leaf=40, random_state=SEED).fit(train[X_cols], y_tr)
preds["gradient boosting"] = hgb.predict(test[X_cols])
preds["train mean (no information)"] = np.full(len(test), y_tr.mean())

metrics = pd.DataFrame({n: {"MAE (days)": mean_absolute_error(y_te, p), "R2": r2_score(y_te, p)}
                        for n, p in preds.items()}).T.sort_values("MAE (days)")
print(metrics.round(3).to_string())

# paired bootstrap by company: is boosting really better than "same as last filing"?
uniq, inv = np.unique(test["co"].to_numpy(), return_inverse=True)
s_nv = np.bincount(inv, np.abs(y_te - preds["same as last filing"]))
s_gb = np.bincount(inv, np.abs(y_te - preds["gradient boosting"])); cnt = np.bincount(inv)
diffs = []
for _ in range(1000):
    pick = rng.integers(0, len(uniq), len(uniq))
    diffs.append((s_gb[pick].sum() - s_nv[pick].sum()) / cnt[pick].sum())
ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
print(f"\\nBoosting minus same-as-last (MAE, days): {np.mean(diffs):.3f}  95% interval {ci[0]:.3f} to {ci[1]:.3f}")
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].barh(metrics.index, metrics["MAE (days)"], color="#4c78a8"); ax[0].invert_yaxis()
ax[0].set_xlabel("Mean absolute error on the test period (days)"); ax[0].set_title("Forecasting next half-year's days to pay")
ax[1].hexbin(test["prev_days"], y_te, gridsize=40, mincnt=1, cmap="Blues", bins="log")
ax[1].plot([0, 120], [0, 120], color="#e45756", lw=1); ax[1].set_xlim(0, 120); ax[1].set_ylim(0, 120)
ax[1].set_xlabel("Days to pay, previous filing"); ax[1].set_ylabel("Days to pay, next filing (actual)")
ax[1].set_title("Last time is most of the story"); plt.tight_layout(); plt.show()

base = mean_absolute_error(y_te, hgb.predict(test[X_cols])); imp = {}
for c in X_cols:
    t = test[X_cols].copy(); t[c] = rng.permutation(t[c].to_numpy())
    imp[c] = mean_absolute_error(y_te, hgb.predict(t)) - base
imp = pd.Series(imp).sort_values(ascending=False)
print("Permutation importance (MAE days added when the feature is shuffled):"); print(imp.head(6).round(3).to_string())
""")

md("""
## 4. Price the decision: wait, or take cash now at a fee
Per 100 of invoice value: waiting costs `RATE × days / 365` (cost of funds while the money is owed); taking cash now costs `FEE`. So take cash now when forecast days exceed `FEE / RATE × 365`. **Fee and cost of funds are assumptions**, which is why section 5 varies them.
""")

code("""
def cost_per_100(take_now, days, fee, rate):
    return float(np.where(take_now, 100 * fee, 100 * rate * days / 365).mean())

def policies(fee, rate):
    thr = fee / rate * 365
    pol = {"always wait": np.zeros(len(y_te), bool), "always take cash now": np.ones(len(y_te), bool),
           "forecast = last filing": preds["same as last filing"] > thr,
           "forecast = gradient boosting": preds["gradient boosting"] > thr,
           "oracle (knows the real days)": y_te > thr}
    return thr, {k: cost_per_100(v, y_te, fee, rate) for k, v in pol.items()}

thr, cost = policies(FEE, RATE)
best_fixed = min(cost["always wait"], cost["always take cash now"])
saving = best_fixed - cost["forecast = gradient boosting"]
saving_vs_naive = cost["forecast = last filing"] - cost["forecast = gradient boosting"]
print(f"break-even: {thr:.1f} days"); print(pd.Series(cost).round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(list(cost), list(cost.values()), color=["#bab0ac", "#bab0ac", "#4c78a8", "#59a14f", "#f28e2b"]); ax.invert_yaxis()
ax.set_xlabel("Average cost per 100 of invoice (assumed 1% fee, 10% cost of funds)"); plt.tight_layout(); plt.show()
""")

md("""
## 5. How fragile is the saving?
The same comparison across a grid of fees and costs of funds.
""")

code("""
fees = [0.005, 0.0075, 0.01, 0.015, 0.02]; rates = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
grid = np.zeros((len(rates), len(fees)))
for i, r in enumerate(rates):
    for j, f in enumerate(fees):
        _, c = policies(f, r)
        grid[i, j] = min(c["always wait"], c["always take cash now"]) - c["forecast = gradient boosting"]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.imshow(grid, cmap="Greens", aspect="auto")
ax.set_xticks(range(len(fees)), [f"{f*100:g}%" for f in fees]); ax.set_yticks(range(len(rates)), [f"{r*100:g}%" for r in rates])
ax.set_xlabel("Early-payment fee"); ax.set_ylabel("Cost of funds (annual)"); ax.set_title("Saving per 100 vs best fixed policy")
for i in range(len(rates)):
    for j in range(len(fees)):
        ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if grid[i, j] > 0.2 else "black")
plt.tight_layout(); plt.show()

last = df.sort_values("end").groupby("co").tail(1); last = last[last["end"] >= "2025-07-01"]
""")

md("""
## 6. Headline numbers (computed in this run)
""")

code("""
best_model = metrics.index[0]
display(Markdown(f'''
- **Forecast accuracy.** Best model on the test period: **{best_model}**, mean absolute error **{metrics.loc[best_model, "MAE (days)"]:.2f} days** (R2 {metrics.loc[best_model, "R2"]:.2f}). "Same as last filing" gets **{metrics.loc["same as last filing", "MAE (days)"]:.2f}** and "no information" gets **{metrics.loc["train mean (no information)", "MAE (days)"]:.2f}**.
- **Boosting vs the naive baseline.** Boosting changes the error by **{np.mean(diffs):+.2f} days** (95% interval {ci[0]:+.2f} to {ci[1]:+.2f}). Almost all the signal is the previous filing's days ({imp.index[0]}: {imp.iloc[0]:.1f} days of error when shuffled; every other feature under {imp.iloc[1]:.1f}).
- **The decision.** At an assumed {FEE*100:g}% fee and {RATE*100:g}% cost of funds the break-even is **{thr:.1f} days**. Cost per 100 of invoice: always wait **{cost["always wait"]:.3f}**, always take cash **{cost["always take cash now"]:.3f}**, forecast-based **{cost["forecast = gradient boosting"]:.3f}**, oracle **{cost["oracle (knows the real days)"]:.3f}**. Saving vs the best fixed policy: **{saving:.3f} per 100** (about {saving*10000:,.0f} per 1,000,000 invoiced a year). Saving vs the naive forecast: only **{saving_vs_naive:.4f} per 100**.
- **Fragile.** Across the fee and cost-of-funds grid the saving runs from **{grid.min():.2f} to {grid.max():.2f} per 100**, because buyers cluster near 30 and 60 days.
- **Latest filers** ({len(last):,} companies, filings from mid-2025): median **{last["days"].median():.0f} days**; **{(last["days"]>30).mean()*100:.0f}%** report an average over 30 days; **{(last["days"]>45).mean()*100:.0f}%** over 45; **{(last["p60p"]>5).mean()*100:.0f}%** say more than 5% of invoices were paid after 60 days.
'''))
""")

md("""
## 7. Limits and what I would not claim
- These are **company-level, half-yearly, self-reported averages**, not invoices. Nothing here is an invoice-level clearing or matching claim.
- The "oracle" ignores single-invoice noise, so it is a floor, not a target.
- **Fee and cost of funds are assumptions.** The saving is real in this data but sensitive to them (section 5).
- Entry errors were counted and dropped (section 1); amended filings keep the latest.
- This Kaggle copy has the free-text columns removed, and two of them survive only as True/False flags. The GitHub project reads the full official file; its features use the same two flags and they carry almost no weight.
- No company is named or ranked here. Averages describe filings, not the quality of any firm.

Code and write-up: https://github.com/RoshanZameer-DS/uk-payment-behaviour
""")

nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = pathlib.Path(__file__).with_name("uk-payment-behaviour.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
