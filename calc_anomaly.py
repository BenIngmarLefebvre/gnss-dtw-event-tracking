import sys
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.random import default_rng
import tqdm
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import holoviews as hv
import hvplot.pandas


from data_handling import *
from dtw import *
from dtw_numba import *
from event_detection import find_and_select_events#


station_ids = [
    'ABRA','ALUM','CAFJ','CATA','CBAA','CJNT','COLO','GOLG',
    'JBAL','LCEN','PUNJ','SALC','SOCM','SRSA','TAVA','TERO',
    'TIL2','TRNC','TUCU','TUZG','UNSA','UTUR','YCBA'
]
data_dir = Path("../data/").resolve()

def process_station(station_id):
    filepath = data_dir / f"{station_id}_corrected.txt"
    df = (
        read_remove_monthly_daily_mean_split(filepath)
        .tz_localize("UTC")
        .tz_convert("America/Argentina/Buenos_Aires")
    )
    wet_e, wet_n = get_wet_grad(station_id, data_dir)
    df["Wet Grad. E (mm)"] = wet_e
    df["Wet Grad. N (mm)"] = wet_n
    return station_id, df

with ProcessPoolExecutor() as executor:
    results = list(
        tqdm.tqdm(
            executor.map(process_station, station_ids),
            total=len(station_ids)
        )
    )
stations = dict(results)

with open("../data/all_stations.pkl", "wb") as f:
    pickle.dump(stations, f, protocol=pickle.HIGHEST_PROTOCOL)