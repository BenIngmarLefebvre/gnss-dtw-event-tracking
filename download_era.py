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
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS   = [f"{d:02d}" for d in range(1, 32)]   # CDS ignores invalid dates
TIMES  = [f"{h:02d}:00" for h in range(24)]

VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
]

OUT_DIR = Path("data/era5_wind")
OUT_DIR.mkdir(parents=True, exist_ok=True)

c = cdsapi.Client()

# ── 4. Download (6-month steps) ───────────────────────────────────────
HALF_YEARS = [
    ("01", ["01","02","03","04","05","06"]),
    ("07", ["07","08","09","10","11","12"]),
]

for year in YEARS:
    for half, months in HALF_YEARS:
        out_file = OUT_DIR / f"era5_surface_wind_{year}_{half}.nc"
        if out_file.exists():
            print(f"  skip {out_file.name} (exists)")
            continue
        print(f"  downloading surface wind {year} months {months[0]}–{months[-1]} ...")
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable":     VARIABLES,
                "year":         str(year),
                "month":        months,
                "day":          DAYS,
                "time":         TIMES,
                "area":         AREA,
                "format":       "netcdf",
            },
            str(out_file),
        )

print("Download abgeschlossen.")