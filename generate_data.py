"""
Retail Sales Data Generator — for forecasting
Simulates 2 years of daily sales for a Bahrain retail business
with realistic trend, weekly seasonality, and Ramadan/Eid effects.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

start = datetime(2023, 1, 1)
end = datetime(2024, 12, 31)
dates = pd.date_range(start, end, freq="D")

# Approx Ramadan windows (sales spike) and Eid
ramadan_2023 = pd.date_range("2023-03-23", "2023-04-20")
ramadan_2024 = pd.date_range("2024-03-11", "2024-04-08")
eid_days = pd.to_datetime(["2023-04-21","2023-04-22","2023-06-28",
                            "2024-04-10","2024-04-11","2024-06-16"])

rows = []
base = 2800  # base daily sales in BHD
for i, d in enumerate(dates):
    # upward trend (~18% growth/year)
    trend = base * (1 + 0.00045 * i)
    # weekly: Fri/Sat higher (Bahrain weekend)
    wd = d.weekday()  # Mon=0
    weekly = {4: 1.35, 5: 1.30, 3: 1.10}.get(wd, 0.92)
    # monthly seasonality (summer dip, winter peak)
    month = 1 + 0.12 * np.sin((d.dayofyear / 365) * 2 * np.pi + 1.5)
    # ramadan effect
    rmd = 1.45 if (d in ramadan_2023 or d in ramadan_2024) else 1.0
    eid = 1.8 if d in eid_days else 1.0
    noise = np.random.normal(1, 0.06)

    sales = trend * weekly * month * rmd * eid * noise
    rows.append({
        "date": d.strftime("%Y-%m-%d"),
        "sales_bhd": round(max(sales, 500), 2),
        "transactions": int(sales / np.random.uniform(8, 12)),
        "is_weekend": wd in (4, 5),
        "is_ramadan": bool(d in ramadan_2023 or d in ramadan_2024),
    })

df = pd.DataFrame(rows)
df.to_csv("data/daily_sales.csv", index=False)
print(f"✅ Generated {len(df)} days of sales")
print(f"   Total: BD {df['sales_bhd'].sum():,.0f}")
print(f"   Daily avg: BD {df['sales_bhd'].mean():,.0f}")
print(f"   Range: {df['date'].min()} → {df['date'].max()}")
