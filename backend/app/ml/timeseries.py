"""Time-series analysis: trend/seasonality, stationarity, autocorrelation and backtested forecasting."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..tools.charts import COLORS, fig_json, style

warnings.filterwarnings("ignore")
FREQ = {"D": ("D", 7, "day"), "W": ("W", 52, "week"), "M": ("MS", 12, "month"), "Q": ("QS", 4, "quarter"), "Y": ("YS", None, "year"), "H": ("h", 24, "hour")}


def _guess(idx: pd.DatetimeIndex) -> str:
    med = pd.Series(idx.sort_values()).diff().dropna().median()
    if pd.isna(med):
        return "D"
    h = med / pd.Timedelta(hours=1)
    return "H" if h < 20 else "D" if h < 24 * 5 else "W" if h < 24 * 20 else "M" if h < 24 * 80 else "Q" if h < 24 * 250 else "Y"


def analyze(df, date_col, value_col, agg="mean", freq="auto", horizon=12, seed=42) -> dict:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning  # noqa: F401
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import acf, adfuller
    d = pd.DataFrame({"t": pd.to_datetime(df[date_col], errors="coerce"), "v": pd.to_numeric(df[value_col], errors="coerce")}).dropna()
    if len(d) < 12:
        raise ValueError("Need at least 12 rows with both a date and a value.")
    key = _guess(pd.DatetimeIndex(d.t)) if freq == "auto" else freq
    off, period, unit = FREQ[key]
    s = d.set_index("t")["v"].sort_index().resample(off).agg(agg if agg in ("mean", "sum", "median", "min", "max", "count") else "mean")
    gaps = int(s.isna().sum())
    s = s.interpolate(limit_direction="both")
    n = len(s)
    if n < 10:
        raise ValueError(f"Only {n} {unit}s after grouping. Choose a finer time step.")
    s = s.asfreq(off)
    notes, tables, figs = [], [], {}
    if gaps:
        notes.append(f"{gaps} {unit}(s) had no data and were filled by interpolation.")
    seasonal_ok = bool(period and n >= 2 * period + 2)
    out = {"frequency": unit, "points": n, "start": str(s.index[0].date()), "end": str(s.index[-1].date()), "period": period if seasonal_ok else None}
    # ---- decomposition
    if seasonal_ok:
        dec = seasonal_decompose(s, model="additive", period=period, extrapolate_trend="freq")
        resid = dec.resid.dropna()
        ts_strength = max(0.0, 1 - resid.var() / (resid + dec.trend.loc[resid.index]).var())
        ss_strength = max(0.0, 1 - resid.var() / (resid + dec.seasonal.loc[resid.index]).var())
        out["trend_strength"], out["seasonal_strength"] = float(ts_strength), float(ss_strength)
        notes.append(f"Trend strength {ts_strength:.2f} and seasonal strength {ss_strength:.2f} (0 = none, 1 = very strong). " +
                     ("There is a clear repeating pattern every %d %ss." % (period, unit) if ss_strength > .4 else "Seasonality is weak."))
        f = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=("Observed", "Trend", "Seasonal pattern", "What is left over"))
        for i, (ser, c) in enumerate(((dec.observed, COLORS[0]), (dec.trend, COLORS[1]), (dec.seasonal, COLORS[2]), (dec.resid, "#8a8f98")), 1):
            f.add_trace(go.Scatter(x=ser.index.tolist(), y=ser.round(4).tolist(), mode="lines", line={"color": c, "width": 1.6}, showlegend=False), row=i, col=1)
        figs["decomposition"] = fig_json(style(f, "Trend, seasonality and noise", 640))
    else:
        notes.append("Not enough history to separate seasonality (needs at least two full cycles).")
    # ---- stationarity + autocorrelation
    try:
        adf = adfuller(s.to_numpy(), autolag="AIC")
        out["adf_p"] = float(adf[1])
        notes.append(f"The series is stable over time (ADF p = {adf[1]:.3f}): its average and spread do not drift." if adf[1] < .05
                     else f"The series trends or drifts (ADF p = {adf[1]:.3f}), so forecasts rely on that movement continuing.")
    except Exception:
        pass
    lags = min(30, n // 2 - 1)
    a, conf = acf(s.to_numpy(), nlags=lags, alpha=0.05)
    cf = go.Figure(go.Bar(x=list(range(lags + 1)), y=a.tolist(), marker_color=COLORS[0]))
    band = 1.96 / np.sqrt(n)
    cf.add_hline(y=band, line={"dash": "dot", "color": "#9aa5b1"}); cf.add_hline(y=-band, line={"dash": "dot", "color": "#9aa5b1"})
    cf.update_xaxes(title=f"Lag ({unit}s)"); cf.update_yaxes(title="Correlation with the past")
    figs["acf"] = fig_json(style(cf, "Autocorrelation: how much today resembles the past", 320))
    # ---- backtest: hold out the end and compare simple and ETS models
    h = int(max(1, min(horizon, 60)))
    hold = int(min(h, max(3, n // 5)))
    train, test = s.iloc[:-hold], s.iloc[-hold:]

    def ets_fit(y):
        best, best_aic = None, np.inf
        for trend in (None, "add"):
            for seas in ((None, "add") if (period and len(y) >= 2 * period + 2) else (None,)):
                try:
                    m = ETSModel(y, error="add", trend=trend, damped_trend=(trend == "add"), seasonal=seas, seasonal_periods=period if seas else None).fit(disp=False, maxiter=200)
                    if m.aic < best_aic:
                        best, best_aic = (m, f"ETS(trend={'damped' if trend else 'none'}, season={'yes' if seas else 'no'})"), m.aic
                except Exception:
                    continue
        if best is None:
            raise ValueError("Could not fit a model to this series.")
        return best

    def naive(y, k):
        return pd.Series([y.iloc[-1]] * k)

    def snaive(y, k):
        p = period if seasonal_ok else 1
        return pd.Series([y.iloc[-p + (i % p)] for i in range(k)])

    def drift(y, k):
        slope = (y.iloc[-1] - y.iloc[0]) / max(len(y) - 1, 1)
        return pd.Series([y.iloc[-1] + slope * (i + 1) for i in range(k)])
    cand = {"Repeat last value": naive, "Linear drift": drift}
    if seasonal_ok:
        cand["Repeat last season"] = snaive
    preds = {k: np.asarray(fn(train, hold)) for k, fn in cand.items()}
    ets_name = None
    try:
        m, ets_name = ets_fit(train)
        preds[ets_name] = m.get_prediction(start=len(train), end=len(train) + hold - 1).predicted_mean.to_numpy()
    except Exception:
        pass
    rows = []
    for name, p in preds.items():
        e = test.to_numpy() - p
        nz = np.abs(test.to_numpy()) > 1e-9
        rows.append({"model": name, "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAPE %": float(np.mean(np.abs(e[nz] / test.to_numpy()[nz])) * 100) if nz.any() else None})
    bt = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    winner = bt.loc[0, "model"]
    tables.append({"title": f"Backtest: each model predicted the last {hold} {unit}s it had not seen", "columns": list(bt.columns), "rows": bt.round(4).astype(object).where(bt.notna(), None).values.tolist()})
    bf = go.Figure([go.Scatter(x=train.index[-3 * hold:].tolist(), y=train.iloc[-3 * hold:].tolist(), name="history", line={"color": "#9aa5b1"}),
                    go.Scatter(x=test.index.tolist(), y=test.tolist(), name="actual", line={"color": COLORS[0], "width": 3})] +
                   [go.Scatter(x=test.index.tolist(), y=p.tolist(), name=nme, mode="lines", line={"dash": "dot"}) for nme, p in preds.items()])
    figs["backtest"] = fig_json(style(bf, "Backtest: predictions vs what really happened", 380))
    # ---- final forecast with the winning model
    idx = pd.date_range(s.index[-1], periods=h + 1, freq=off)[1:]
    if winner.startswith("ETS"):
        m, _ = ets_fit(s)
        fr = m.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=0.05)
        mean, lo, hi = fr["mean"].to_numpy(), fr["pi_lower"].to_numpy(), fr["pi_upper"].to_numpy()
    else:
        fn = cand[winner]
        mean = np.asarray(fn(s, h))
        sd = float(bt.loc[0, "RMSE"])
        lo, hi = mean - 1.96 * sd * np.sqrt(np.arange(1, h + 1)), mean + 1.96 * sd * np.sqrt(np.arange(1, h + 1))
    ff = go.Figure([go.Scatter(x=s.index.tolist(), y=s.tolist(), name="history", line={"color": COLORS[0]}),
                    go.Scatter(x=list(idx) + list(idx[::-1]), y=list(hi) + list(lo[::-1]), fill="toself", fillcolor="rgba(194,109,58,0.18)", line={"width": 0}, name="95% range", hoverinfo="skip"),
                    go.Scatter(x=idx.tolist(), y=mean.tolist(), name="forecast", line={"color": COLORS[1], "width": 3})])
    ff.update_yaxes(title=value_col)
    figs["forecast"] = fig_json(style(ff, f"Forecast for the next {h} {unit}s ({winner})", 420))
    fc = pd.DataFrame({"date": [str(x.date()) for x in idx], "forecast": mean, "low": lo, "high": hi})
    tables.append({"title": "Forecast values", "columns": list(fc.columns), "rows": fc.round(4).astype(object).values.tolist()})
    best = bt.loc[0]
    base = bt[bt.model == "Repeat last value"]["RMSE"].iloc[0]
    notes.append(f"Best model on the backtest: {winner} (typical error {best['RMSE']:.3g}). " + (f"That is {(1 - best['RMSE'] / base) * 100:.0f}% better than simply repeating the last value." if best["RMSE"] < base * 0.98 and winner != "Repeat last value" else "It does not clearly beat repeating the last value, so treat the forecast with caution."))
    out.update({"winner": winner, "horizon": h, "notes": notes, "tables": tables, "figures": figs, "summary": f"{n} {unit}s from {out['start']} to {out['end']}. Forecast with {winner}."})
    return out
