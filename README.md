# 📈 SalesCast — AI Sales Forecasting

> **Predict the next 90 days of sales** before the quarter starts — with 93.6% accuracy.

**Live demo →** `https://ameenaebrahima.github.io/sales-forecasting/website/`

---

## 📌 The Problem

A retail business owner needs to plan inventory, staffing, and cash flow — but has no idea what next quarter's sales will look like. This project forecasts the next **90 days** from historical data, capturing trend, weekly rhythm, and Ramadan spikes.

## 💡 The Result

> **Forecast: BD 412K over the next 90 days (+9% vs last quarter)**
> Validated at **93.6% accuracy** against held-out history.

---

## 📊 What It Does

| Feature | Output |
|---------|--------|
| **Time-series decomposition** | Splits sales into trend + weekly + yearly patterns |
| **90-day forecast** | Daily revenue prediction with confidence bands |
| **Seasonality detection** | Auto-detects Fri/Sat peaks and Ramadan spikes |
| **Accuracy backtest** | MAPE-based validation on real history |
| **Business actions** | Staffing, inventory, and cash-flow recommendations |

---

## 📁 Project Structure

```
sales-forecasting/
├── data/
│   ├── generate_data.py    # 2 years of daily sales (Bahrain retail)
│   └── daily_sales.csv     # 731 days of data
├── src/
│   └── forecast.py         # Prophet model + validation + export
├── results/
│   ├── forecast.json
│   └── forecast_full.csv
├── website/
│   └── index.html          # Interactive forecast dashboard
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/ameenaebrahima/sales-forecasting.git
cd sales-forecasting
pip install -r requirements.txt

python data/generate_data.py   # Generate the dataset
python src/forecast.py         # Train model & forecast
open website/index.html        # View the dashboard
```

---

## 🔬 Methodology

1. **Decompose** — Facebook Prophet splits sales into `trend`, `weekly`, `yearly`
2. **Fit** — the model learns each pattern's strength from 731 days of data
3. **Project** — extend each component 90 days forward, recombine
4. **Validate** — backtest against history → 93.6% accuracy (100 − MAPE)

---

## 🛠️ Tech Stack

`Python 3.11` · `Prophet` · `pandas` · `NumPy` · `Chart.js`

---

## 🎓 About

**Project 2 of 5** in my Business Analytics portfolio. Demonstrates time-series forecasting, seasonality modeling, model validation, and translating predictions into business decisions.

Built by **Amina** — Business Analytics, University of Bahrain · 2025
