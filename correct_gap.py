import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

data_dir = Path("../data/")

station_ids = [
    'ABRA','ALUM','CAFJ','CATA','CBAA','CJNT','COLO','GOLG',
    'JBAL','LCEN','PUNJ','SALC','SOCM','SRSA','TAVA','TERO',
    'TIL2','TRNC','TUCU','TUZG','UNSA','UTUR','YCBA'
]

VARS_TO_CORRECT = [
    "Int. Water Vapor (kg/m2)",
    "Wet Grad. N (mm)",
    "Wet Grad. E (mm)"
]

def apply_midnight_correction(series):
    series = series.resample("5min").interpolate("time")
    df = pd.DataFrame({"value": series})
    df["date"] = df.index.date
    df["time"] = df.index.time
    midnight_mask = df["time"] == pd.Timestamp("00:00").time()
    gaps = df.loc[midnight_mask, "value"] - df["value"].shift(1)[midnight_mask]
    gap_map = gaps.rename(index=lambda x: x.date())
    df["gap"] = df["date"].map(gap_map).fillna(0)
    df["pos"] = df.groupby("date").cumcount()
    df["n"] = df.groupby("date")["value"].transform("size")
    ramp = df["gap"] * (1 - df["pos"] / df["n"])
    return df["value"] - ramp

def correct_station(station_id):
    df = pd.read_csv(
        data_dir / f"{station_id}.txt",
        delimiter="\t",
        index_col=0
    )
    df.index = pd.to_datetime(df.index)
    for var in VARS_TO_CORRECT:
        if var not in df.columns:
            continue
        df[f"{var}_corrected"] = apply_midnight_correction(df[var])
    s_raw = df[VARS_TO_CORRECT[0]].astype("float32").sort_index()
    start = s_raw.index.min().floor("5min")
    end   = s_raw.index.max().ceil("5min")
    grid = pd.date_range(start=start, end=end, freq="5min")
    valid = pd.Series(False, index=grid, dtype="bool")
    valid.loc[s_raw.index.intersection(grid)] = True
    df["valid"] = valid
    return station_id, df

if __name__ == "__main__":
    results = {}
    with ProcessPoolExecutor(max_workers=20) as executor:
        for station_id, df_corrected in executor.map(correct_station, station_ids):
            results[station_id] = df_corrected
            df_corrected.to_csv(data_dir / f"{station_id}_corrected.txt", sep="\t")