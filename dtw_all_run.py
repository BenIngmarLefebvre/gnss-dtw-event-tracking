from pathlib import Path
import hvplot.pandas
import matplotlib.pyplot as plt
from numpy.random import default_rng
import holoviews as hv
import tqdm
import numpy as np
from data_handling import *
from dtw import *

from dtw_numba import *
from joblib import Parallel, delayed
from event_detection import find_and_select_events
hv.extension('bokeh')
import itertools

import pickle
from joblib import Parallel, delayed
from tqdm import tqdm
from contextlib import contextmanager
import joblib
import time

@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback

    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()


with open("data/all_stations.pkl", "rb") as f:
    stations = pickle.load(f)
    
vallay = stations.keys()
pairs = list(itertools.permutations(vallay, 2))

event_selection_col="norm_sum"
event_detect_col="anomaly"
event_quantile=0.9
penalty=0.5
tau=pd.Timedelta("48h")
tau_str=f"{int(tau.total_seconds() // 3600)}h"
basep=Path("data/")

with tqdm_joblib(
    tqdm(
        total=len(pairs),
        desc="Processing pairs",
        unit="pair",
        smoothing=0.1,          
        mininterval=0.5,        
        dynamic_ncols=True      
    )
) as progress_bar:

    va = Parallel(n_jobs=19, backend="loky", batch_size=1)(
        delayed(analyze_sattion_pair)(
            stations, p0, p1,
            event_selection_col,
            event_detect_col,
            event_quantile,
            penalty,
            n_jobs=1,
            tau=tau,
            n_mcr=1000,
        )
        for p0, p1 in pairs
    )

events_valley=pd.concat(va)
events_valley.to_pickle(f"data/results/{event_detect_col}_{event_detect_col}_{event_quantile}_penalty{penalty}_padding{tau_str}_new_mc.pkl")

