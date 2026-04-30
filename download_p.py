import cdsapi
import pandas as pd
import xarray as xr
import numpy as np
from pathlib import Path
from visualisation import *

# ── 1. Stations laden ────────────────────────────────────────────────
station_map, station_geo = plot_station_map("data/stations.csv")
STATIONS = [
    {"name": row["Station"], "lat": row["lat_dd"], "lon": row["lon_dd"]}
    for _, row in station_geo.iterrows()
]

# ── 2. Bounding Box ──────────────────────────────────────────────────
lats = station_geo["lat_dd"]
lons = station_geo["lon_dd"]
BUFFER = 3.0
AREA = [
    float(lats.max() + BUFFER),
    float(lons.min() - BUFFER),
    float(lats.min() - BUFFER),
    float(lons.max() + BUFFER),
]
print("Download AREA:", AREA)

# ── 3. Settings ──────────────────────────────────────────────────────
YEARS = range(2010, 2023)
VARIABLES = ["surface_pressure"]
TIMES = [f"{h:02d}:00" for h in range(24)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS   = [f"{d:02d}" for d in range(1, 32)]  # CDS ignores invalid dates automatically

OUT_DIR = Path("data/era5_sp")
OUT_DIR.mkdir(parents=True, exist_ok=True)

c = cdsapi.Client()

# ── 4. Download — one file per year ──────────────────────────────────
for year in YEARS:
    out_file = OUT_DIR / f"era5_sp_{year}.nc"

    if out_file.exists():
        print(f"  skip {out_file.name} (exists)")
        continue

    print(f"  downloading {year} ...")
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": VARIABLES,
            "year": str(year),
            "month": MONTHS,
            "day": DAYS,
            "time": TIMES,
            "area": AREA,
            "format": "netcdf",
        },
        str(out_file),
    )

print("Download abgeschlossen.")