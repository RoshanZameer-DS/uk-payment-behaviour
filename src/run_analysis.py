"""UK payment behaviour: forecast how long big buyers take to pay, then price the cash decision.

Run: python src/run_analysis.py   (from the project folder, after src/download_data.py)
Writes results/results.json and figures in results/.
Data: UK Payment Practices Reports (large companies, half-yearly, self-reported averages).
All money numbers (cost of funds, early-payment fee) are ASSUMPTIONS, not data.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 7
rng = np.random.default_rng(SEED)

# ---------- assumptions (illustrative) ----------
FEE = 0.010            # early-payment discount / factoring fee: 1.0% of invoice value, paid up front
RATE = 0.10            # supplier's annual cost of funds
TODAY = pd.Timestamp("2026-12-04")
TRAIN_END = pd.Timestamp("2024-03-31")   # forecast targets ending on/before this date train the model
TEST_START = pd.Timestamp("2025-01-01")  # forecast targets ending on/after this date are the test set

# ---------- load and clean (every drop is counted) ----------
raw = pd.read_csv(ROOT / "data/raw/payment_practices.csv", low_memory=False)
log = {"rows_in_file": len(raw)}
df = raw.rename(columns={
    "Company number": "co", "Average time to pay": "days",
    "% Invoices paid within 30 days": "p30", "% Invoices paid between 31 and 60 days": "p60",
    "% Invoices paid later than 60 days": "p60p", "% Invoices not paid within agreed terms": "late_terms",
    "% Invoices not paid due to dispute": "dispute",
    "Shortest (or only) standard payment period": "terms_min",
    "Longest standard payment period": "terms_max", "Maximum contractual payment period": "terms_cap",
    "E-Invoicing offered": "einv", "Supply-chain financing offered": "scf",
    "Participates in payment codes": "codes", "Payment terms have changed": "terms_changed",
    "Policy Regime": "regime"})
df["start"] = pd.to_datetime(df["Start date"], errors="coerce")
df["end"] = pd.to_datetime(df["End date"], errors="coerce")
df["filed"] = pd.to_datetime(df["Filing date"], errors="coerce")
for c in ["days", "p30", "p60", "p60p", "late_terms", "dispute", "terms_min", "terms_max", "terms_cap"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
for c in ["einv", "scf"]:
    df[c] = df[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
# these two columns are free text: "codes" names a payment code or says "No"; "terms_changed" is blank
# unless the company describes a change
df["codes"] = np.where(df["codes"].isna(), np.nan, (df["codes"].astype(str).str.strip().str.lower() != "no").astype(float))
df["terms_changed"] = df["terms_changed"].notna().astype(float)
df["regime"] = df["regime"].map({"Regime-1": 1, "Regime-2": 2, "Regime-3": 3})
df["period_days"] = (df["end"] - df["start"]).dt.days


def drop(mask, name):
    global df
    log[name] = int((~mask).sum())
    df = df[mask].copy()


drop(df["end"].between("2017-01-01", TODAY) & df["start"].notna(), "dropped_bad_dates")
drop(df["period_days"].between(100, 400), "dropped_odd_period_length")
drop(df["co"].notna() & df["days"].notna(), "dropped_missing_company_or_days")
drop(df["days"].between(0, 365), "dropped_days_outside_0_365_entry_errors")
s = df[["p30", "p60", "p60p"]].sum(axis=1)
drop(s.between(97, 103), "dropped_buckets_not_summing_to_100")
df = df.sort_values(["co", "end", "filed"])
log["dropped_duplicate_company_period_kept_latest_filing"] = int(df.duplicated(["co", "end"], keep="last").sum())
df = df.drop_duplicates(["co", "end"], keep="last").reset_index(drop=True)
log["clean_filings"] = len(df)
log["companies"] = int(df["co"].nunique())

# ---------- forecasting pairs: previous filing -> next filing, about 6 months apart ----------
g = df.groupby("co")
for k in ["end", "days"]:
    df[f"prev_{k}"] = g[k].shift(1)
    df[f"prev2_{k}"] = g[k].shift(2)
df["gap"] = (df["end"] - df["prev_end"]).dt.days
df["gap2"] = (df["prev_end"] - df["prev2_end"]).dt.days
df["n_prior"] = g.cumcount()
feat_prev = ["days", "p30", "p60", "p60p", "late_terms", "dispute", "terms_min", "terms_max",
             "terms_cap", "einv", "scf", "codes", "terms_changed", "period_days", "regime"]
prev = g[feat_prev].shift(1).add_prefix("prev_")
pairs = pd.concat([df[["co", "end", "days", "gap", "gap2", "prev2_days", "n_prior"]], prev], axis=1)
log["pairs_before_gap_filter"] = int(pairs["prev_days"].notna().sum())
pairs = pairs[pairs["prev_days"].notna() & pairs["gap"].between(120, 260)].copy()
pairs.loc[~pairs["gap2"].between(120, 260), "prev2_days"] = np.nan
log["forecast_pairs"] = len(pairs)
X_cols = [c for c in pairs.columns if c.startswith("prev_")] + ["gap", "n_prior"]
train = pairs[pairs["end"] <= TRAIN_END]
test = pairs[pairs["end"] >= TEST_START]
log["train_pairs"], log["test_pairs"] = len(train), len(test)
log["test_companies"] = int(test["co"].nunique())
y_tr, y_te = train["days"].to_numpy(), test["days"].to_numpy()

# ---------- forecasters ----------
preds = {}
preds["naive: same as last filing"] = test["prev_days"].to_numpy()
preds["average of last two filings"] = np.where(test["prev2_days"].notna(),
                                                (test["prev_days"] + test["prev2_days"]) / 2,
                                                test["prev_days"]).astype(float)
ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
ridge.fit(train[X_cols], y_tr)
preds["ridge regression"] = ridge.predict(test[X_cols])
hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                    max_leaf_nodes=15, min_samples_leaf=40, random_state=SEED)
hgb.fit(train[X_cols], y_tr)
preds["gradient boosting"] = hgb.predict(test[X_cols])
preds["train mean (no information)"] = np.full(len(test), y_tr.mean())

metrics = {n: {"MAE_days": float(mean_absolute_error(y_te, p)), "R2": float(r2_score(y_te, p))}
           for n, p in preds.items()}

# paired bootstrap by company: is boosting really better than "same as last time"?
cos = test["co"].to_numpy()
uniq, inv = np.unique(cos, return_inverse=True)
e_nv = np.abs(y_te - preds["naive: same as last filing"])
e_gb = np.abs(y_te - preds["gradient boosting"])
sum_nv = np.bincount(inv, e_nv)
sum_gb = np.bincount(inv, e_gb)
cnt = np.bincount(inv)
diffs = []
for _ in range(1000):
    pick = rng.integers(0, len(uniq), len(uniq))
    diffs.append((sum_gb[pick].sum() - sum_nv[pick].sum()) / cnt[pick].sum())
boot = {"mae_gb_minus_naive_days": float(np.mean(diffs)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}

# by outcome size: where does the forecast miss?
test = test.assign(naive=preds["naive: same as last filing"], gb=preds["gradient boosting"])
test["jump"] = (test["days"] - test["prev_days"]).abs()
by_year = {}
for yr, d in test.groupby(test["end"].dt.year):
    by_year[int(yr)] = {"n": len(d), "naive_MAE": float((d["days"] - d["naive"]).abs().mean()),
                        "gb_MAE": float((d["days"] - d["gb"]).abs().mean())}
big_move = float((test["jump"] > 10).mean())

# ---------- pricing layer: wait for the buyer, or take cash now at a fee ----------
# Per 100 of invoice value. Waiting costs RATE * days/365 (cost of funds while the money is owed);
# taking cash now costs FEE. Rule: take cash now when forecast days > FEE / RATE * 365.


def cost_per_100(factor_mask, days, fee, rate):
    return float(np.where(factor_mask, 100 * fee, 100 * rate * days / 365).mean())


def policies(fee, rate):
    thr = fee / rate * 365
    out = {"never take cash now (always wait)": np.zeros(len(y_te), bool),
           "always take cash now": np.ones(len(y_te), bool),
           "forecast = last filing": preds["naive: same as last filing"] > thr,
           "forecast = gradient boosting": preds["gradient boosting"] > thr,
           "oracle (knows the real days)": y_te > thr}
    return thr, {k: cost_per_100(v, y_te, fee, rate) for k, v in out.items()}, \
        {k: float(v.mean()) for k, v in out.items()}


thr, cost, share = policies(FEE, RATE)
best_fixed = min(cost["never take cash now (always wait)"], cost["always take cash now"])
decision = {"break_even_days": thr, "cost_per_100_invoice": cost, "share_taken_now": share,
            "best_fixed_policy_cost": best_fixed,
            "gb_saving_vs_best_fixed_per_100": best_fixed - cost["forecast = gradient boosting"],
            "gb_saving_vs_naive_per_100": cost["forecast = last filing"] - cost["forecast = gradient boosting"]
            if "forecast = last filing" in cost else cost["forecast = last filing"]}
decision["gb_saving_vs_naive_per_100"] = cost["forecast = last filing"] - cost["forecast = gradient boosting"]
decision["oracle_gap_closed_by_gb_pct"] = float(
    100 * (best_fixed - cost["forecast = gradient boosting"]) / (best_fixed - cost["oracle (knows the real days)"]))
decision["per_1m_annual_invoicing_gb_vs_best_fixed_gbp"] = decision["gb_saving_vs_best_fixed_per_100"] * 10000

fees = [0.005, 0.0075, 0.01, 0.015, 0.02]
rates = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
grid = np.zeros((len(rates), len(fees)))
grid_nv = np.zeros_like(grid)
for i, r in enumerate(rates):
    for j, f in enumerate(fees):
        _, c, _ = policies(f, r)
        bf = min(c["never take cash now (always wait)"], c["always take cash now"])
        grid[i, j] = bf - c["forecast = gradient boosting"]
        grid_nv[i, j] = c["forecast = last filing"] - c["forecast = gradient boosting"]
sens = {"fees": fees, "rates": rates, "gb_saving_vs_best_fixed_per_100": grid.round(4).tolist(),
        "gb_saving_vs_naive_per_100": grid_nv.round(4).tolist()}

# ---------- descriptive facts worth knowing ----------
last = df.sort_values("end").groupby("co").tail(1)
last = last[last["end"] >= "2025-07-01"]
desc = {"latest_filers_2025H2_on": len(last),
        "median_days_latest": float(last["days"].median()),
        "share_avg_over_30_days": float((last["days"] > 30).mean()),
        "share_avg_over_45_days": float((last["days"] > 45).mean()),
        "share_with_more_than_5pct_over_60_days": float((last["p60p"] > 5).mean()),
        "pearson_prev_days_vs_days_test": float(np.corrcoef(test["prev_days"], y_te)[0, 1]),
        "share_test_with_change_over_10_days": big_move}
imp = {}
# permutation importance on the test set (days of MAE added when a feature is shuffled)
base = mean_absolute_error(y_te, hgb.predict(test[X_cols]))
for c in X_cols:
    t = test[X_cols].copy()
    t[c] = rng.permutation(t[c].to_numpy())
    imp[c] = float(mean_absolute_error(y_te, hgb.predict(t)) - base)
imp = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

res = {"assumptions": {"fee": FEE, "annual_cost_of_funds": RATE}, "cleaning": log,
       "forecast_metrics_test": metrics, "bootstrap_gb_vs_naive": boot, "by_test_year": by_year,
       "decision": decision, "sensitivity": sens, "descriptive": desc,
       "permutation_importance_MAE_days": imp}
(OUT / "results.json").write_text(json.dumps(res, indent=2))

# ---------- figures ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
names = list(metrics)
order = sorted(names, key=lambda n: metrics[n]["MAE_days"])
ax[0].barh(order, [metrics[n]["MAE_days"] for n in order], color="#4c78a8")
ax[0].invert_yaxis()
ax[0].set_xlabel("Mean absolute error on the test period (days)")
ax[0].set_title("Forecasting next half-year's days to pay")
ax[1].hexbin(test["prev_days"], y_te, gridsize=40, mincnt=1, cmap="Blues", bins="log")
ax[1].plot([0, 120], [0, 120], color="#e45756", lw=1)
ax[1].set_xlim(0, 120); ax[1].set_ylim(0, 120)
ax[1].set_xlabel("Days to pay, previous filing"); ax[1].set_ylabel("Days to pay, next filing (actual)")
ax[1].set_title("Last time is most of the story")
plt.tight_layout(); plt.savefig(OUT / "forecast.png", dpi=140); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
labs = list(cost)
ax[0].barh(labs, [cost[k] for k in labs], color=["#bab0ac", "#bab0ac", "#4c78a8", "#59a14f", "#f28e2b"])
ax[0].invert_yaxis()
ax[0].set_xlabel("Average cost per 100 of invoice (assumed 1% fee, 10% cost of funds)")
ax[0].set_title("Decision policies on the test period")
im = ax[1].imshow(grid, cmap="Greens", aspect="auto")
ax[1].set_xticks(range(len(fees)), [f"{f*100:g}%" for f in fees])
ax[1].set_yticks(range(len(rates)), [f"{r*100:g}%" for r in rates])
ax[1].set_xlabel("Early-payment fee"); ax[1].set_ylabel("Cost of funds (annual)")
ax[1].set_title("Saving per 100 vs best fixed policy")
for i in range(len(rates)):
    for j in range(len(fees)):
        ax[1].text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8,
                   color="white" if grid[i, j] > 0.2 else "black")
plt.tight_layout(); plt.savefig(OUT / "decision.png", dpi=140); plt.close()
print(json.dumps(res, indent=1)[:6000])
