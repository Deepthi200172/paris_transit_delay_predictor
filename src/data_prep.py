# src/data_prep.py
import os
import numpy as np
import pandas as pd

# we fix random seed for reproducibility
rng = np.random.default_rng(42)

# --- generate 20k synthetic metro trips ---
N = 20000
lines = rng.choice(["M1", "M4", "M7", "RER_A"], size=N)
stations = rng.choice(["LA_DEFENSE", "CHATELET", "NATION", "BASTILLE"], size=N)
direction = rng.choice(["EAST", "WEST"], size=N)
weekday = rng.choice(["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"], size=N)
headway = rng.integers(60, 480, size=N)           # seconds between trains
temp_c = rng.normal(12, 6, size=N).clip(-5, 35)
precip = np.abs(rng.normal(1.0, 1.5, size=N))     # mm
rush = (weekday < "SAT") & (headway < 240)        # crude rush-hour proxy

# label: delayed if headway long + rain + rush
logit = -2.0 + 0.004 * headway + 0.25 * (precip > 1.5) + 0.7 * rush.astype(int)
p = 1 / (1 + np.exp(-logit))
delayed = (rng.random(N) < p).astype(int)

df = pd.DataFrame({
    "line_id": lines,
    "station_id": stations,
    "direction": direction,
    "weekday": weekday,
    "headway_sec": headway,
    "temp_c": temp_c,
    "precip_mm": precip,
    "is_rush_hour": rush.astype(int),
    "delayed": delayed,
    "weather_text": np.where(precip > 1.0, "light rain", "clear sky")
})

# create the data folder if not exists
os.makedirs("data", exist_ok=True)

# split: last 3k → test; previous 3k → val
train, val, test = df.iloc[:-6000], df.iloc[-6000:-3000], df.iloc[-3000:]
train.to_parquet("data/train.parquet")
val.to_parquet("data/val.parquet")
test.to_parquet("data/test.parquet")

print("✅ Saved datasets:",
      {"train": len(train), "val": len(val), "test": len(test)})
print(df.head())
