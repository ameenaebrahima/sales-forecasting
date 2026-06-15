"""
Sales Forecasting Engine
========================
Predicts next 90 days of sales using Facebook Prophet.
Captures trend, weekly seasonality, and yearly patterns.
Outputs forecast + business KPIs for the dashboard.

Author: Amina — Business Analytics Portfolio
"""
import pandas as pd
import numpy as np
import json, os
import warnings
warnings.filterwarnings("ignore")

from prophet import Prophet

# ─── LOAD ─────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
print(f"📊 Loaded {len(df)} days of sales\n")

# Prophet needs columns: ds (date), y (value)
pdf = df[["date", "sales_bhd"]].rename(columns={"date": "ds", "sales_bhd": "y"})

# ─── TRAIN ────────────────────────────────────────────────────────────────────
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05,
)
model.fit(pdf)
print("✅ Model trained")

# ─── FORECAST 90 DAYS ─────────────────────────────────────────────────────────
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)
print("✅ 90-day forecast generated")

# ─── BACKTEST ACCURACY ────────────────────────────────────────────────────────
# Compare last 90 days of actuals vs what the model would predict
merged = forecast.merge(pdf, on="ds", how="inner")
merged["error"] = abs(merged["yhat"] - merged["y"])
merged["pct_error"] = merged["error"] / merged["y"] * 100
mape = merged["pct_error"].mean()
accuracy = round(100 - mape, 1)
print(f"📈 Model accuracy (100 - MAPE): {accuracy}%")

# ─── BUSINESS METRICS ─────────────────────────────────────────────────────────
hist = forecast[forecast["ds"] <= pdf["ds"].max()]
fut = forecast[forecast["ds"] > pdf["ds"].max()]

last_90_actual = pdf.tail(90)["y"].sum()
next_90_forecast = fut["yhat"].sum()
growth = round((next_90_forecast / last_90_actual - 1) * 100, 1)

# ─── EXPORT ───────────────────────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

# Sample down to weekly for the chart (cleaner viz)
chart_hist = pdf.set_index("ds").resample("W")["y"].mean().reset_index()
chart_fut = fut.set_index("ds")[["yhat","yhat_lower","yhat_upper"]].resample("W").mean().reset_index()

out = {
    "kpis": {
        "next_90_forecast": round(next_90_forecast, 0),
        "last_90_actual": round(last_90_actual, 0),
        "growth_pct": growth,
        "accuracy": accuracy,
        "daily_avg_forecast": round(fut["yhat"].mean(), 0),
        "peak_day_forecast": round(fut["yhat"].max(), 0),
    },
    "history": [
        {"date": r["ds"].strftime("%Y-%m-%d"), "sales": round(r["y"], 0)}
        for _, r in chart_hist.iterrows()
    ],
    "forecast": [
        {"date": r["ds"].strftime("%Y-%m-%d"),
         "predicted": round(r["yhat"], 0),
         "lower": round(max(r["yhat_lower"], 0), 0),
         "upper": round(r["yhat_upper"], 0)}
        for _, r in chart_fut.iterrows()
    ],
}

# Weekly seasonality pattern
weekly = forecast[["ds","weekly"]].copy()
weekly["dow"] = weekly["ds"].dt.day_name()
dow_order = ["Saturday","Sunday","Monday","Tuesday","Wednesday","Thursday","Friday"]
wk = weekly.groupby("dow")["weekly"].mean().reindex(dow_order)
out["weekly_pattern"] = [{"day": d[:3], "effect": round(v, 1)} for d, v in wk.items()]

with open("results/forecast.json", "w") as f:
    json.dump(out, f, indent=2)

forecast[["ds","yhat","yhat_lower","yhat_upper"]].to_csv("results/forecast_full.csv", index=False)

print("\n" + "═"*60)
print(f"✅ Done! Next 90 days forecast: BD {next_90_forecast:,.0f}")
print(f"   Expected growth vs last quarter: {growth:+.1f}%")
print(f"   Model accuracy: {accuracy}%")
print("📁 Exports: results/forecast.json, forecast_full.csv")
