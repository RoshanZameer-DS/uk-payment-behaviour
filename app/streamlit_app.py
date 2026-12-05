"""UK payment behaviour: wait for the money, or take cash now?

Interactive layer on the project's test results. It reads the 18,523 forecast/actual pairs from the
2025-2026 test period (app/test_predictions.csv.gz) and re-prices the decision live for any fee and
cost of funds. Fee and cost of funds are ASSUMPTIONS you set, not data.
Run: streamlit run app/streamlit_app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

REPO = "https://github.com/RoshanZameer-DS/uk-payment-behaviour"
NOTEBOOK = "https://www.kaggle.com/code/roshanrz/uk-payment-behaviour-wait-or-take-cash-now"

st.set_page_config(page_title="UK Payment Behaviour: Wait or Take Cash Now?", page_icon="💷", layout="wide")

st.markdown(
    """
    <style>
    .block-container{padding-top:2rem;max-width:1150px}
    .big{font-size:2.1rem;font-weight:800;line-height:1.1}
    .card{border:1px solid rgba(128,128,128,.28);border-radius:16px;padding:18px 20px;height:100%}
    .card .k{font-size:.82rem;opacity:.7;text-transform:uppercase;letter-spacing:.06em}
    .take{background:rgba(47,214,163,.13);border-color:rgba(47,214,163,.5)}
    .wait{background:rgba(110,168,255,.13);border-color:rgba(110,168,255,.5)}
    .warn{border-left:4px solid #ffb454;background:rgba(255,180,84,.10);padding:10px 14px;border-radius:0 10px 10px 0}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "test_predictions.csv.gz")


data = load()
PREV, Y, GB = data["prev_days"].to_numpy(), data["days"].to_numpy(), data["gb"].to_numpy()


def cost_per_100(take_now: np.ndarray, days: np.ndarray, fee: float, rate: float) -> float:
    """Waiting costs the supplier's cost of funds while the money is owed; taking cash now costs the fee."""
    return float(np.where(take_now, 100 * fee, 100 * rate * days / 365).mean())


def policy_costs(fee: float, rate: float) -> dict:
    thr = fee / rate * 365
    rules = {
        "Always wait": np.zeros(len(Y), bool),
        "Always take cash now": np.ones(len(Y), bool),
        "Forecast = last filing": PREV > thr,
        "Forecast = gradient boosting": GB > thr,
        "Perfect hindsight (oracle)": Y > thr,
    }
    return {k: cost_per_100(v, Y, fee, rate) for k, v in rules.items()}


def saving_vs_best_fixed(c: dict) -> float:
    return min(c["Always wait"], c["Always take cash now"]) - c["Forecast = gradient boosting"]


# ---------------------------------------------------------------- header
st.title("UK payment behaviour: wait for the money or take cash now?")
st.write(
    "Large UK companies must publish how long they take to pay suppliers. This app re-prices a supplier's choice "
    "on filings the model never saw (2025 to 2026): **wait for the buyer, or take cash now at a fee.** "
    "Set your own fee and cost of funds on the left."
)

with st.sidebar:
    st.header("Your assumptions")
    fee = st.slider("Early-payment fee (% of invoice)", 0.25, 3.0, 1.0, 0.05) / 100
    rate = st.slider("Your annual cost of funds (%)", 3.0, 25.0, 10.0, 0.5) / 100
    st.caption("These are assumptions, not data. The project's default is 1% and 10%.")
    st.markdown(f"[Code on GitHub]({REPO})  \n[Kaggle notebook]({NOTEBOOK})")

thr = fee / rate * 365
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="card"><div class="k">Break-even days to pay</div><div class="big">{thr:.1f}</div>'
            f"<div>Take cash now if the buyer will take longer than this.</div></div>", unsafe_allow_html=True)
c2.markdown(f'<div class="card"><div class="k">Buyers above break-even</div><div class="big">{(Y > thr).mean():.0%}</div>'
            f"<div>Share of test-period filings that actually paid slower than that.</div></div>", unsafe_allow_html=True)
c3.markdown(f'<div class="card"><div class="k">Median days to pay</div><div class="big">{np.median(Y):.0f}</div>'
            f"<div>Across {len(Y):,} filings in the 2025 to 2026 test period.</div></div>", unsafe_allow_html=True)

tab_one, tab_pol, tab_sens, tab_about = st.tabs(
    ["Decide for one buyer", "How the policies compare", "Sensitivity", "Limits and data"])

# ---------------------------------------------------------------- tab 1
with tab_one:
    st.subheader("Try a buyer")
    a, b = st.columns([1, 1])
    last = a.slider("Days this buyer took to pay in its last report", 0, 120, 45)
    invoice = b.number_input("Invoice value (£)", min_value=1000, value=100_000, step=5_000)

    width = 2
    mask = np.abs(PREV - last) <= width
    while mask.sum() < 80 and width < 15:
        width += 1
        mask = np.abs(PREV - last) <= width
    sim = Y[mask]
    p10, p50, p90 = np.percentile(sim, [10, 50, 90])
    exp_wait = float((100 * rate * sim / 365).mean())
    cost_take = 100 * fee
    take = exp_wait > cost_take
    share_late = float((sim > thr).mean())

    left, right = st.columns([1, 1.2])
    with left:
        verdict = "TAKE CASH NOW" if take else "WAIT FOR THE BUYER"
        css = "take" if take else "wait"
        st.markdown(
            f'<div class="card {css}"><div class="k">Suggested choice at your assumptions</div>'
            f'<div class="big">{verdict}</div>'
            f"<p>Cost per 100 invoiced: waiting <b>{exp_wait:.2f}</b> vs cash now <b>{cost_take:.2f}</b>. "
            f"On £{invoice:,.0f} that is about <b>£{abs(exp_wait - cost_take) * invoice / 100:,.0f}</b> "
            f"{'saved by taking cash now' if take else 'saved by waiting'}, on average.</p></div>",
            unsafe_allow_html=True)
        st.write("")
        st.markdown(
            f"Buyers who reported **{last - width} to {last + width} days** last time ({mask.sum():,} cases) "
            f"actually paid in **{p10:.0f} to {p90:.0f} days** next time (middle 80%), median **{p50:.0f}**. "
            f"**{share_late:.0%}** of them paid slower than your break-even of {thr:.0f} days.")
    with right:
        hist = pd.DataFrame({"days": np.clip(sim, 0, 120)})
        base = alt.Chart(hist).mark_bar(color="#6ea8ff", opacity=.85).encode(
            x=alt.X("days:Q", bin=alt.Bin(maxbins=30), title="Days to pay at the next report (actual)"),
            y=alt.Y("count():Q", title="Buyers"))
        rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color="#ffb454", strokeWidth=3).encode(x="x:Q")
        label = alt.Chart(pd.DataFrame({"x": [thr], "t": [f"break-even {thr:.0f} d"]})).mark_text(
            align="left", dx=5, dy=-4, color="#ffb454", baseline="bottom").encode(x="x:Q", y=alt.value(12), text="t:N")
        st.altair_chart((base + rule + label).properties(height=300), width="stretch")
    st.caption("This uses what similar buyers actually did in the test period, not a fresh model run. "
               "Last time's value is most of the story: the gradient boosting model adds very little to it.")

# ---------------------------------------------------------------- tab 2
with tab_pol:
    costs = policy_costs(fee, rate)
    best_fixed = min(costs["Always wait"], costs["Always take cash now"])
    save = saving_vs_best_fixed(costs)
    st.subheader("Average cost per 100 invoiced, on the test period")
    chart_df = pd.DataFrame({"policy": list(costs), "cost": list(costs.values())})
    colors = {"Always wait": "#8a94b8", "Always take cash now": "#8a94b8", "Forecast = last filing": "#6ea8ff",
              "Forecast = gradient boosting": "#2fd6a3", "Perfect hindsight (oracle)": "#ffb454"}
    chart_df["color"] = chart_df["policy"].map(colors)
    bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=6).encode(
        y=alt.Y("policy:N", sort=None, title=None),
        x=alt.X("cost:Q", title="Cost per 100 invoiced (lower is better)", scale=alt.Scale(zero=True)),
        color=alt.Color("color:N", scale=None), tooltip=["policy", alt.Tooltip("cost:Q", format=".3f")])
    txt = bars.mark_text(align="left", dx=4).encode(text=alt.Text("cost:Q", format=".3f"))
    st.altair_chart((bars + txt).properties(height=270), width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("Saving vs the best fixed rule", f"{save:.3f} per 100")
    m2.metric("Per £1m invoiced a year", f"£{save * 10_000:,.0f}")
    m3.metric("Boosting vs 'same as last time'",
              f"{costs['Forecast = last filing'] - costs['Forecast = gradient boosting']:.4f} per 100")
    st.markdown(
        '<div class="warn"><b>Read this before quoting the saving.</b> It comes from using <i>any</i> forecast '
        "instead of a fixed rule, not from the fancy model: at 1% and 10% the gradient boosting model beats "
        "'same as last time' by 0.0004 per 100. The oracle needs to know the real days, so it is a ceiling, "
        "not something you can do.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- tab 3
with tab_sens:
    st.subheader("How fragile is the saving?")
    st.write("Saving per 100 invoiced of the gradient boosting rule versus the best fixed rule, for other fees and "
             "costs of funds. It is near zero in many cells because buyers cluster around 30 and 60 days.")
    fees = [0.005, 0.0075, 0.01, 0.015, 0.02]
    rates = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
    rows = [{"Fee": f"{f * 100:g}%", "Cost of funds": f"{r * 100:g}%", "saving": saving_vs_best_fixed(policy_costs(f, r))}
            for r in rates for f in fees]
    heat = pd.DataFrame(rows)
    base = alt.Chart(heat).encode(
        x=alt.X("Fee:O", sort=[f"{f * 100:g}%" for f in fees], title="Early-payment fee"),
        y=alt.Y("Cost of funds:O", sort=[f"{r * 100:g}%" for r in rates], title="Annual cost of funds"))
    cells = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("saving:Q", scale=alt.Scale(scheme="tealblues", domain=[0, 0.3]), legend=None))
    nums = base.mark_text(fontSize=13).encode(text=alt.Text("saving:Q", format=".3f"),
                                              color=alt.condition(alt.datum.saving > 0.17, alt.value("white"),
                                                                  alt.value("#10203f")))
    st.altair_chart((cells + nums).properties(height=360), width="stretch")
    st.caption(f"Range across this grid: {heat['saving'].min():.3f} to {heat['saving'].max():.3f} per 100.")

# ---------------------------------------------------------------- tab 4
with tab_about:
    st.subheader("What this is and what it is not")
    st.markdown(
        f"""
- **Data:** UK Department for Business and Trade, *Payment Practices Reports*, published under the
  Open Government Licence v3.0. Each row is a large company's **self-reported half-yearly average**, not an invoice.
- **Test:** the model was trained on filings up to 31 March 2024 and priced on 18,523 forecast pairs
  (6,164 companies) from 2025 to 2026.
- **Not covered:** matching or clearing individual payments, any single named company, and real fee or financing quotes.
  The fee and cost of funds are yours to set.
- **Forecast quality:** gradient boosting misses by 4.26 days on average, repeating the last filing by 4.45,
  and a no-information guess by 13.8.
- **Why only three columns here:** the app ships the test-period forecasts, not the raw data (which holds
  company names and free text). Company identifiers are not in the app's data file.

[Code]({REPO}) · [Kaggle notebook]({NOTEBOOK}) · Built by Roshan Zameer with AI tools (ChatGPT, Claude); numbers come from the repository.
        """)
