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

def _valid_starts(compare_ts, n, exclude_start=None, exclude_end=None):
    valid = compare_ts["valid"].values
    idx   = compare_ts.index
    m     = len(valid)
    if m < n:
        return np.array([], dtype=int)

    # Cumsum-Trick: Anzahl True-Werte in jedem Fenster [i, i+n) in O(m)
    cum        = np.concatenate(([0], np.cumsum(valid)))
    window_sum = cum[n:] - cum[:m - n + 1]   # shape: (m-n+1,)
    candidates = np.where(window_sum == n)[0] # nur vollständig gültige Fenster

    # Event-Fenster ausschließen
    if exclude_start is not None and exclude_end is not None:
        slice_starts = idx[candidates]
        slice_ends   = idx[candidates + n - 1]
        keep         = (slice_ends < exclude_start) | (slice_starts > exclude_end)
        candidates   = candidates[keep]

    return candidates

def build_mc_dataset(
    t1_obs,
    compare_ts,
    event_detect_col,
    mc_n,
    event_start,
    event_end,
    dtype=np.float32,
    max_overlap_frac=0.10,
    random_state=None,
):
    import bisect

    L        = len(t1_obs)
    comp     = compare_ts[event_detect_col].values
    # overlap(s,u) = max(0, L - |s-u|) ≤ max_ol  ⟺  |s-u| ≥ min_gap
    min_gap  = L - int(np.floor(max_overlap_frac * L))  # e.g. L=100 → min_gap=90

    candidates = _valid_starts(compare_ts, L, event_start, event_end)
    if len(candidates) == 0:
        print("[WARN] build_mc_dataset: no valid candidate positions found.")
        return None

    rng      = np.random.default_rng(random_state)
    shuffled = rng.permutation(candidates)

    selected_starts = []   # kept sorted for bisect
    for s in shuffled:
        # binary search: is there any selected start in (s-min_gap, s+min_gap)?
        lo = bisect.bisect_left(selected_starts, s - min_gap + 1)
        if lo < len(selected_starts) and selected_starts[lo] < s + min_gap:
            continue
        bisect.insort(selected_starts, s)
        if len(selected_starts) == mc_n:
            break

    if len(selected_starts) < mc_n:
        pass
        #print(f"[INFO] build_mc_dataset: returning {len(selected_starts)}/{mc_n} slices "
         #     f"(maximum possible with ≤{max_overlap_frac:.0%} overlap).")

    Y = np.empty((len(selected_starts), L), dtype=dtype)
    for i, s in enumerate(selected_starts):
        Y[i] = comp[s : s + L].astype(dtype, copy=False)
    return Y