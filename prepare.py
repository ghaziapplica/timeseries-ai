"""One-time local aggregation of the original minute readings."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
if __name__ == "__main__":
    raw = pd.read_csv(root.parent / "household_power_consumption.txt", sep=";",
                      usecols=[0, 1, 2], na_values=["?"])
    raw.index = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H:%M:%S")
    hourly = raw.Global_active_power.resample("h").agg(["mean", "size", "count"])
    hourly.to_csv(root / "data/hourly.csv", index_label="Time", float_format="%.6f")
    print(hourly.sum(), len(hourly))
