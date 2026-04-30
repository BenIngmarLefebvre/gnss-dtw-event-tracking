import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d
import re


def get_wet_grad(station, base_path, delimiter="\t"):
    filepath = base_path / f"{station}_corrected.txt"

    df = pd.read_csv(
        filepath,
        delimiter=delimiter,
        index_col=0,
        parse_dates=[0],
    )

    df = df.tz_localize("UTC").tz_convert("America/Argentina/Buenos_Aires")

    return (
        df["Wet Grad. E (mm)_corrected"],
        df["Wet Grad. N (mm)_corrected"],
    )


def read_and_interpolate_iwv(
    filepath,
    delimiter="\t",
    column="Int. Water Vapor (kg/m2)_corrected",
    freq="5min",
    interpolate_method="time",   
    dtype="float32",
):
    df = pd.read_csv(filepath, delimiter=delimiter, index_col=0, parse_dates=[0])

    s_raw = df[column].astype(dtype).sort_index()


    start = s_raw.index.min().floor(freq)
    end   = s_raw.index.max().ceil(freq)
    grid = pd.date_range(start=start, end=end, freq=freq)


    s = s_raw.reindex(grid)


    valid = s_raw.index.isin(grid)
    valid = pd.Series(False, index=grid, dtype="bool")
    valid.loc[s_raw.index.intersection(grid)] = True
    s = s.interpolate(method=interpolate_method, limit_direction="both")
    s = s.bfill().ffill()

    return s, valid


def compute_iwv_anomalies(
    s: pd.Series,
    window=288 * 30,
    smooth_window=6,
    dtype="float32",
):

    vals = s.to_numpy(dtype=dtype)
    sigma_season = window / 4.0
    season_vals = gaussian_filter1d(vals, sigma=sigma_season, mode="nearest")
    seasonality = pd.Series(season_vals, index=s.index, name="seasonality")

    detrended = (s - seasonality).rename("detrended")

    time_of_day = detrended.index.time
    daily_pattern_full = detrended.groupby(time_of_day).transform("median").rename("daily_pattern")

    anomaly = (detrended - daily_pattern_full).rename("anomaly")

    sigma_smooth = smooth_window / 5.0
    smoothed_vals = gaussian_filter1d(
        anomaly.to_numpy(dtype=dtype),
        sigma=sigma_smooth,
        mode="nearest",
    )
    smoothed = pd.Series(smoothed_vals, index=s.index, name="smoothed anomaly")

    out = pd.DataFrame(index=s.index)
    out["Int. Water Vapor (kg/m2)"] = s
    out["seasonality"] = seasonality
    out["detrended"] = detrended
    out["daily_pattern"] = daily_pattern_full
    out["anomaly"] = anomaly
    out["smoothed anomaly"] = smoothed
    return out


def read_remove_monthly_daily_mean_split(
    filepath,
    delimiter="\t",
    window=288 * 30,
    smooth_window=6,
):
    s,valid = read_and_interpolate_iwv(filepath, delimiter=delimiter)
    anom=compute_iwv_anomalies(s, window=window, smooth_window=smooth_window)
    anom["valid"]=valid
    return anom


def select_event_ts(event_ts, compare_ts, event, tau, event_detect_col, mc_rand=False):
    start = event.start
    end   = event.end

    if tau is not None:
        start_ext = start - tau
        end_ext   = end + tau
    else:
        start_ext = start
        end_ext   = end

    start_ext_comp = start_ext
    end_ext_comp   = end_ext

    if mc_rand != False:
        shift = random_timeshift(max_shift=mc_rand)
        start_ext_comp = start_ext + shift
        end_ext_comp   = end_ext + shift

    # bounds check
    if (
        start_ext < event_ts.index.min()
        or end_ext > event_ts.index.max()
        or start_ext_comp < compare_ts.index.min()
        or end_ext_comp > compare_ts.index.max()
    ):
        return np.array([]), np.array([])

    # slice windows
    event_slice = event_ts.loc[start_ext:end_ext]
    comp_slice  = compare_ts.loc[start_ext_comp:end_ext_comp]

    # check validity
    if "valid" in event_slice.columns:
        if not event_slice["valid"].all():
            return np.array([]), np.array([])

    if "valid" in comp_slice.columns:
        if not comp_slice["valid"].all():
            return np.array([]), np.array([])

    t1 = event_slice[event_detect_col].values
    t2 = comp_slice[event_detect_col].values

    return t1, t2


def select_random_t2(
    selected_event,
    compare_ts,
    event_detect_col,
    exclude_start=None,
    exclude_end=None,
    random_state=None,
    max_attempts=500,
):
    n = len(selected_event)
    comp  = compare_ts[event_detect_col].values
    valid = compare_ts["valid"].values
    idx   = compare_ts.index
    m     = len(comp)

    if n == 0 or m <= n:
        return np.array([])

    rng = np.random.default_rng(random_state)

    for _ in range(max_attempts):
        start_i = int(rng.integers(0, m - n))
        end_i   = start_i + n


        if exclude_start is not None and exclude_end is not None:
            slice_start = idx[start_i]
            slice_end   = idx[end_i - 1]
            if not (slice_end < exclude_start or slice_start > exclude_end):
                continue

        if np.all(valid[start_i:end_i]):
            return comp[start_i:end_i]

    return np.array([])

def build_mc_dataset(
    t1_obs,
    compare_ts,
    event_detect_col,
    mc_n,
    event_start,   
    event_end,     
    dtype=np.float32,
):
    L = len(t1_obs)
    Y = np.empty((mc_n, L), dtype=dtype)

    for i in range(mc_n):
        random_slice = select_random_t2(
            t1_obs,
            compare_ts,
            event_detect_col,
            exclude_start=event_start,
            exclude_end=event_end,
        )
        if random_slice is None or len(random_slice) != L:
            return None
        Y[i] = random_slice.astype(dtype, copy=False)

    return Y
    