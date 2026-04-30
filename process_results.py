import numpy as np
import pandas as pd
import re
import geopandas as gpd
from scipy.ndimage import gaussian_filter1d
from dtw_numba import *    

from data_handling import *
from event_detection import *
from visualisation import *


def analyze_alignment_metrics(
    t1, t2, best_path,
    tau=pd.Timedelta("1h"),
    freq=pd.Timedelta("5min")
):
    if best_path is None or best_path.size == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    ii, jj = best_path.T

    tau_samples = int(tau / freq)

    # --- trim edges ---
    if tau_samples > 0:
        ii = ii[tau_samples:-tau_samples]
        jj = jj[tau_samples:-tau_samples]

    if len(ii) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    shifts = jj - ii
    slopes = np.gradient(t1)
    peak_idx = np.argmax(t1)

    mask = (ii <= peak_idx)

    if np.sum(mask) < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    ii = ii[mask]
    jj = jj[mask]
    shifts = shifts[mask]

    # --- 1. Median & IQR ---
    q25, q50, q75 = np.percentile(shifts, [25, 50, 75])
    iqr = float(q75 - q25)
    median_shift = float(q50)

    # --- 2. Max index shift ---
    max_dist = float(np.argmax(t2) - np.argmax(t1))

    # --- 3. Weighted median ---
    if len(np.unique(shifts)) > 3:
        kde = gaussian_kde(shifts)
        density = kde(shifts)
        dens_norm = density / (density.max() + 1e-9)
    else:
        dens_norm = np.ones(len(shifts))

    slope_pos = np.maximum(slopes[ii], 0.0)
    slope_norm = slope_pos / (slope_pos.max() + 1e-9)
    weights = dens_norm * slope_norm

    if np.sum(weights) > 0:
        sort_idx = np.argsort(shifts)
        sorted_shifts = shifts[sort_idx]
        sorted_weights = weights[sort_idx]

        cum_weights = np.cumsum(sorted_weights)
        cutoff = np.sum(sorted_weights) / 2.0

        weighted_median = float(
            sorted_shifts[np.searchsorted(cum_weights, cutoff)]
        )
    else:
        weighted_median = median_shift

    xc_deriv_shift = _xc_deriv_shift(t1, t2)
    return median_shift, iqr, max_dist, weighted_median, xc_deriv_shift


def _xc_deriv_shift(t1, t2):
    """
    Schätzt den Zeitversatz zwischen t1 und t2 über die Kreuzkorrelation
    ihrer Ableitungen.

    Ableitungen werden z-normiert, damit Amplitudenunterschiede den
    Lag nicht verzerren. Bei flachen Signalen (std ≈ 0) wird np.nan
    zurückgegeben.

    Returns
    -------
    float
        Geschätzter Lag in Samples.
        Positiv → t2-Ableitung ist gegenüber t1 nach rechts verschoben,
                  d.h. t2 reagiert später als t1.
    """
    d1 = np.gradient(t1.astype(float))
    d2 = np.gradient(t2.astype(float))

    # z-Normierung — robust gegenüber Amplitudenunterschieden
    std1, std2 = d1.std(), d2.std()
    if std1 < 1e-9 or std2 < 1e-9:
        return np.nan

    d1 = (d1 - d1.mean()) / std1
    d2 = (d2 - d2.mean()) / std2

    # Vollständige Kreuzkorrelation; Länge = 2*N - 1
    xc = np.correlate(d2, d1, mode="full")

    # Lag 0 liegt bei Index N-1
    lag = int(np.argmax(xc)) - (len(t1) - 1)
    return float(lag)




def most_propagated(sig_events):
    return (
        sig_events.groupby("start")
        .size()
        .reset_index(name="n_connected")
        .sort_values("n_connected", ascending=False)
        .reset_index(drop=True)
    )


def get_dists(path):
    _, gdf = plot_station_map(path)

    gdf_utm = gdf.to_crs(epsg=32719)

    pairs = []
    for _, row_i in gdf_utm.iterrows():
        for _, row_j in gdf_utm.iterrows():
            pairs.append(
                {
                    "station_1": row_i["Station"],
                    "station_2": row_j["Station"],
                    "Distance_km": row_i.geometry.distance(row_j.geometry) / 1000,
                }
            )

    return pd.DataFrame(pairs)


def sum_positive_areas(ts):
    df = int_pos_areas(ts["anomaly_compare_station"])
    if df.empty:
        return 0
    return df["sum"].sum()


def max_compare(ts):
    return ts["anomaly_compare_station"].max()

