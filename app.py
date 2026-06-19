# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from data_fred import load_fred, yoy, standardize
from metrics import mae, rmse, smape

from models.dfm import fit_dfm, forecast_dfm
from models.var_svar import fit_var, forecast_var
from models.regime import fit_markov_switching, regime_probs
from models.statespace_kalman import fit_local_level_seasonal, forecast_uc
from models.deep_darts import fit_transformer, forecast_transformer

st.set_page_config(page_title="Macro Forecast Lab", layout="wide")


def make_synthetic_macro_data(start="1990-01-01", periods=180):
    """Deterministic macro-like monthly data for offline app testing."""
    rng = np.random.default_rng(42)
    idx = pd.date_range(start=start, periods=periods, freq="MS")
    t = np.arange(periods)

    inflation_cycle = 0.35 * np.sin(t / 9)
    labor_cycle = 0.55 * np.sin(t / 14 + 1.4)
    growth_cycle = 2.5 * np.sin(t / 18 - 0.6)

    cpi_growth = 0.22 + inflation_cycle / 12 + rng.normal(0, 0.08, periods)
    cpi = 100 + np.cumsum(cpi_growth)
    unrate = np.clip(5.2 + labor_cycle + rng.normal(0, 0.18, periods), 3.2, 9.5)
    fedfunds = np.clip(2.2 + inflation_cycle + 0.25 * labor_cycle + rng.normal(0, 0.12, periods), 0.1, 6.5)
    indpro = 92 + 0.16 * t + growth_cycle + rng.normal(0, 0.7, periods)
    payems = 112000 + 115 * t - 420 * labor_cycle + rng.normal(0, 130, periods)

    return pd.DataFrame(
        {
            "CPIAUCSL": cpi,
            "UNRATE": unrate,
            "FEDFUNDS": fedfunds,
            "INDPRO": indpro,
            "PAYEMS": payems,
        },
        index=idx,
    )

st.title("📈 Macro Forecast Lab (FRED)")

with st.sidebar:
    st.header("Data")
    preset = st.selectbox(
        "Preset bundles",
        [
            "Synthetic test data (offline)",
            "Inflation+Labor+Rates (US)",
            "Growth+Labor (US)",
            "Custom"
        ],
        index=0
    )

    if preset == "Synthetic test data (offline)":
        series_ids = ["CPIAUCSL", "UNRATE", "FEDFUNDS"]
        target = "CPIAUCSL"
        transform = "YoY % (target only)"
    elif preset == "Inflation+Labor+Rates (US)":
        series_ids = ["CPIAUCSL", "UNRATE", "FEDFUNDS"]
        target = "CPIAUCSL"
        transform = "YoY % (target only)"
    elif preset == "Growth+Labor (US)":
        series_ids = ["INDPRO", "UNRATE", "PAYEMS"]
        target = "INDPRO"
        transform = "YoY % (target only)"
    else:
        series_text = st.text_input("FRED series IDs (comma-separated)", "CPIAUCSL,UNRATE,FEDFUNDS")
        series_ids = [s.strip() for s in series_text.split(",") if s.strip()]
        target = st.selectbox("Target series", series_ids)
        transform = st.selectbox("Target transform", ["Level", "YoY %"])

    start = st.text_input("Start date", "1990-01-01")
    horizon = st.slider("Forecast horizon (months)", 3, 36, 12)

    st.header("Model")
    model_name = st.selectbox(
        "Choose model",
        [
            "Compare all models (backtest)",
            "DFM (DynamicFactor)",
            "VAR",
            "Regime Switching (Markov)",
            "State-space (Kalman UC)",
            "Transformer (Darts)",
        ]
    )
    transformer_epochs = st.slider("Transformer epochs", 1, 50, 5)

@st.cache_data(show_spinner=False)
def get_data(series_ids, start, use_synthetic=False):
    if use_synthetic:
        return make_synthetic_macro_data(start=start)[series_ids]
    df = load_fred(series_ids, start=start, freq="MS")
    return df


def unique_cols(cols):
    return list(dict.fromkeys(cols))


def score_forecast(name, y_true, y_pred):
    y_pred = pd.Series(np.asarray(y_pred, dtype=float)[: len(y_true)], index=y_true.index)
    return {
        "Model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }


def darts_to_series(ts):
    if hasattr(ts, "pd_series"):
        return ts.pd_series()
    return ts.to_series()


def run_model_backtest(train, test, series_ids, steps, transformer_epochs):
    rows = []
    forecasts = {}
    y_true = test["target"].iloc[:steps]

    def record(name, values):
        values = pd.Series(np.asarray(values, dtype=float)[:steps], index=y_true.index)
        forecasts[name] = values
        rows.append(score_forecast(name, y_true, values))

    try:
        cols = unique_cols(series_ids + ["target"])
        endog = train[cols].dropna()
        means = endog.mean()
        stds = endog.std(ddof=0).replace(0, np.nan)
        endog_std = ((endog - means) / stds).dropna(axis=1)
        if "target" not in endog_std.columns:
            raise ValueError("Target series has zero variance after standardization.")
        res = fit_dfm(endog_std, k_factors=1, factor_order=1, error_order=1)
        fc = forecast_dfm(res, steps=steps)
        target_fc = fc["target"] * stds["target"] + means["target"]
        record("DFM", target_fc.values)
    except Exception as exc:
        rows.append({"Model": "DFM", "MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "Error": str(exc)})

    try:
        cols = unique_cols(series_ids + ["target"])
        res = fit_var(train[cols].dropna(), maxlags=12, ic="aic")
        fc = forecast_var(res, steps=steps)
        record("VAR", fc["target"].values)
    except Exception as exc:
        rows.append({"Model": "VAR", "MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "Error": str(exc)})

    try:
        res = fit_markov_switching(train["target"], k_regimes=2, switching_variance=True)
        pred = res.predict(start=len(train), end=len(train) + steps - 1)
        record("Regime Switching", pred.values)
    except Exception as exc:
        rows.append({"Model": "Regime Switching", "MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "Error": str(exc)})

    try:
        res = fit_local_level_seasonal(train["target"], seasonal=12)
        fc = forecast_uc(res, steps=steps)
        record("State-space", fc.values)
    except Exception as exc:
        rows.append({"Model": "State-space", "MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "Error": str(exc)})

    try:
        model, train_ts, _ = fit_transformer(
            train["target"],
            input_chunk_length=36,
            output_chunk_length=steps,
            n_epochs=transformer_epochs,
        )
        pred = darts_to_series(forecast_transformer(model, train_ts, steps=steps))
        record("Transformer", pred.values)
    except Exception as exc:
        rows.append({"Model": "Transformer", "MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "Error": str(exc)})

    leaderboard = pd.DataFrame(rows)
    if "RMSE" in leaderboard.columns:
        leaderboard = leaderboard.sort_values("RMSE", na_position="last").reset_index(drop=True)
    return leaderboard, forecasts

try:
    df = get_data(series_ids, start, use_synthetic=preset == "Synthetic test data (offline)")
except Exception as exc:
    st.error("Unable to load the selected FRED data right now.")
    st.caption(str(exc))
    st.info("Use the synthetic offline preset to keep testing the app, or rerun once FRED responds.")
    st.stop()

# Build target series
if transform == "YoY % (target only)":
    df["target"] = yoy(df, target)
else:
    df["target"] = df[target]

df = df.dropna(subset=["target"])

# Train/test split (time-aware)
split = int(len(df) * 0.8)
train = df.iloc[:split]
test  = df.iloc[split:]

st.subheader("Data preview")
st.dataframe(df.tail(10))

col1, col2 = st.columns([2, 1])

with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["target"], mode="lines", name="target"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

with col2:
    st.write("**Series**:", series_ids)
    st.write("**Target**:", target)
    st.write("**Rows**:", len(df))
    st.write("**Train end**:", str(train.index[-1].date()))
    st.write("**Test start**:", str(test.index[0].date()))

st.divider()

# -------------------------
# Run selected model
# -------------------------
if model_name == "Compare all models (backtest)":
    st.subheader("Model comparison backtest")
    steps = min(horizon, len(test))
    if steps < 1:
        st.warning("Not enough test observations for backtesting.")
    else:
        with st.spinner("Running all models on the same train/test split..."):
            leaderboard, forecasts = run_model_backtest(
                train=train,
                test=test,
                series_ids=series_ids,
                steps=steps,
                transformer_epochs=transformer_epochs,
            )

        st.dataframe(
            leaderboard,
            width="stretch",
            hide_index=True,
            column_config={
                "MAE": st.column_config.NumberColumn(format="%.4f"),
                "RMSE": st.column_config.NumberColumn(format="%.4f"),
                "sMAPE": st.column_config.NumberColumn(format="%.2f"),
            },
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=train.index, y=train["target"], mode="lines", name="Train"))
        fig.add_trace(go.Scatter(x=test.index, y=test["target"], mode="lines", name="Test"))
        for name, pred in forecasts.items():
            fig.add_trace(go.Scatter(x=pred.index, y=pred.values, mode="lines", name=name))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")

        error_rows = leaderboard.dropna(subset=["Error"]) if "Error" in leaderboard.columns else pd.DataFrame()
        if not error_rows.empty:
            st.caption("Models with errors are kept in the table so the comparison is auditable.")

elif model_name == "DFM (DynamicFactor)":
    st.subheader("DFM: DynamicFactor (multivariate factors)")
    endog = train[series_ids].copy()
    endog_std = standardize(endog).dropna()

    res = fit_dfm(endog_std, k_factors=1, factor_order=1, error_order=1)
    fc = forecast_dfm(res, steps=horizon)

    st.write(res.summary())

    st.subheader("Forecast (standardized space)")
    st.dataframe(fc.tail())

elif model_name == "VAR":
    st.subheader("VAR (multivariate)")
    var_df = train[series_ids].dropna()
    res = fit_var(var_df, maxlags=12, ic="aic")
    fc = forecast_var(res, steps=horizon)

    st.write(res.summary())

    st.subheader("Forecast")
    st.dataframe(fc.tail())

elif model_name == "Regime Switching (Markov)":
    st.subheader("Regime switching on target (2-regime MarkovRegression)")
    res = fit_markov_switching(train["target"], k_regimes=2, switching_variance=True)

    st.write(res.summary())

    probs = regime_probs(res)
    probs_df = pd.DataFrame(probs)
    probs_df.index = train.index[-len(probs_df):]

    fig = go.Figure()
    for c in probs_df.columns:
        fig.add_trace(go.Scatter(x=probs_df.index, y=probs_df[c], mode="lines", name=f"Regime {c} prob"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

elif model_name == "State-space (Kalman UC)":
    st.subheader("UnobservedComponents (Kalman): local level + seasonal")
    res = fit_local_level_seasonal(train["target"], seasonal=12)

    st.write(res.summary())

    fc = forecast_uc(res, steps=horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train["target"], mode="lines", name="Train"))
    fig.add_trace(go.Scatter(x=test.index, y=test["target"], mode="lines", name="Test"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc.values, mode="lines", name="Forecast"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

    # basic metrics on overlap (if horizon overlaps test window)
    overlap = min(len(test), len(fc))
    if overlap > 0:
        y_true = test["target"].iloc[:overlap]
        y_pred = pd.Series(fc.values[:overlap], index=y_true.index)
        st.write("**MAE**:", mae(y_true, y_pred))
        st.write("**RMSE**:", rmse(y_true, y_pred))
        st.write("**sMAPE**:", smape(y_true, y_pred))

elif model_name == "Transformer (Darts)":
    st.subheader("Deep Learning: Transformer (Darts)")
    model, train_ts, val_ts = fit_transformer(
        train["target"],
        input_chunk_length=36,
        output_chunk_length=horizon,
        n_epochs=transformer_epochs,
    )
    pred = forecast_transformer(model, train_ts, steps=horizon)

    pred_pd = darts_to_series(pred)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train["target"], mode="lines", name="Train"))
    fig.add_trace(go.Scatter(x=test.index, y=test["target"], mode="lines", name="Test"))
    fig.add_trace(go.Scatter(x=pred_pd.index, y=pred_pd.values, mode="lines", name="Forecast"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
