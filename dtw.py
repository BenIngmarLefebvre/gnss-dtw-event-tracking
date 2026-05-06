import numpy as np
from numba import njit
import pandas as pd
import tqdm
from event_detection import find_and_select_events
from joblib import Parallel, delayed
from dtw_numba import *
from scipy.stats import gaussian_kde
from process_results import analyze_alignment_metrics
from data_handling import *

def analyze_sattion_pair(stations, event_station, compare_station,
                         event_selection_col, event_detect_col,
                         event_quantile, penalty, n_jobs, tau,
                         compute_pvalue=True,n_mcr=1000):
    event_ts=stations[event_station]
    compare_ts=stations[compare_station]
    events=find_and_select_events(event_ts,event_detect_col,event_selection_col,event_quantile)

    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_pvalue_for_event)(
            i, events, event_ts, compare_ts,
            event_detect_col, penalty, tau, n_mcr,
            compute_pvalue=compute_pvalue
        )
        for i in range(len(events))
    )
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index("event_idx")
    events = events.join(results_df, how="left")
    events["event_station"]=event_station
    events["compare_station"]=compare_station
    return(events)



def compute_pvalue_for_event(
    event_idx,
    events,
    event_ts,
    compare_ts,
    event_detect_col,
    penalty,
    tau,
    N=1000,
    compute_pvalue=True,
):
    result_out = {
        "event_idx":      event_idx,
        "p_value":        None,
        "xc_score":       None,
        "xc_p_value":     None,
        "xc_deriv_shift": None,
        "median_shift":   None,
        "weighted_median":None,
        "max_dist":       None,
        "d":              None,
        "status":         "error",
        "error":          None,
        "length":         None,
        "iqr":            None,
        "timeseries":     None,
        "dtw_path":       None,
        "mc_n":           None,
    }
    try:
        result = dtw_and_timeshift_wraper(
            event_idx, events, event_ts, compare_ts,
            tau, event_detect_col, penalty, N,
        )
        if result is None or len(result) != 10:
            result_out["status"] = "invalid_return"
            result_out["length"] = 0 if result is None else len(result)
            return result_out

        (ev_idx, t1_obs, t2_obs, d, path,
         median_shift, iqr, max_dist, weighted_median,
         xc_deriv_shift) = result

        if t1_obs is None or t2_obs is None:
            result_out["status"] = "no_data"
            return result_out

        xc_obs = xc_score(t1_obs, t2_obs)

        if compute_pvalue:
            if is_mismatch(t1_obs, t2_obs):
                result_out.update({
                    "p_value":    1.0,
                    "xc_p_value": 1.0,
                    "xc_score":   xc_obs,
                    "status":     "obvious_mismatch",
                })
                return result_out

            Y = build_mc_dataset(
                t1_obs, compare_ts, event_detect_col, N,
                event_start=events.loc[event_idx].start,
                event_end=events.loc[event_idx].end,
            )
            if Y is None or len(Y) == 0:
                result_out["status"] = "mc_failed"
                return result_out

            mc_n_actual = len(Y)

            dists_mc       = dtw_batch_zscore(t1_obs, Y, penalty)
            xc_mc          = np.empty(mc_n_actual)
            mask_mismatch  = np.zeros(mc_n_actual, dtype=bool)

            for i in range(mc_n_actual):
                y_mc = Y[i]
                if is_mismatch(t1_obs, y_mc):
                    mask_mismatch[i] = True
                    xc_mc[i]         = -1e6
                else:
                    xc_mc[i] = xc_score(t1_obs, y_mc)

            dists_mc[mask_mismatch] = 1e6

            p_value    = float(np.mean(dists_mc <= d))
            xc_p_value = float(np.mean(xc_mc >= xc_obs))
        else:
            p_value      = np.nan
            xc_p_value   = np.nan
            mc_n_actual  = None

        E_event_station, E_compare_station = select_event_ts(
            event_ts, compare_ts, events.loc[event_idx], tau, "Wet Grad. E (mm)"
        )
        N_event_station, N_compare_station = select_event_ts(
            event_ts, compare_ts, events.loc[event_idx], tau, "Wet Grad. N (mm)"
        )

        tims = pd.DataFrame({
            "anomaly_event_station":   t1_obs,
            "anomaly_compare_station": t2_obs,
            "E_event_station":         E_event_station,
            "E_compare_station":       E_compare_station,
            "N_event_station":         N_event_station,
            "N_compare_station":       N_compare_station,
        })
        path_df = pd.DataFrame(path, columns=["t1_idx", "t2_idx"])

        result_out.update({
            "p_value":         p_value,
            "xc_score":        xc_obs,
            "xc_p_value":      xc_p_value,
            "median_shift":    median_shift,
            "weighted_median": weighted_median,
            "xc_deriv_shift":  xc_deriv_shift,
            "max_dist":        max_dist,
            "d":               d,
            "status":          "ok",
            "iqr":             iqr,
            "timeseries":      tims,
            "dtw_path":        path_df,
            "mc_n":            mc_n_actual,
        })
        return result_out

    except Exception as e:
        result_out["status"] = "error"
        result_out["error"]  = repr(e)
        return result_out

def dtw_and_timeshift_wraper(ev_idx, top_events, event_ts, compare_ts, tau,
                event_detect_col, penalty, mc_n):

    event = top_events.loc[ev_idx]

    t1_obs, t2_obs = select_event_ts(
        event_ts, compare_ts, event, tau, event_detect_col
    )

    if len(t1_obs) == 0 or len(t2_obs) == 0:
        return ev_idx, None, None, None, None, None, None, None, None

    d_obs, best_path, _ = dtw_zscore_dtw_starter(
        t1_obs, t2_obs,
        penalty=penalty,
        return_matrix=False,
        return_path=True
    )
    m_shift, iqr, max_dist, w_median, xc_deriv_shift = analyze_alignment_metrics(t1_obs, t2_obs, best_path,tau)
    return (
        ev_idx,
        t1_obs.astype(np.float32, copy=False),
        t2_obs,
        float(d_obs),
        best_path,
        m_shift,
        iqr,
        max_dist,
        w_median,
        xc_deriv_shift,  
    )


def dtw_zscore_dtw_starter(t1, t2,penalty,return_matrix,return_path):
    t1z = zscore64(t1)
    t2z = zscore64(t2)
    return(dtw_cpu_with_path_numba(
        t1z, t2z,
        penalty=penalty,
        return_matrix=return_matrix,
        return_path=return_path
    ))

def dtw_batch_zscore(t1_obs, Y, penalty):

    t1z = zscore64(t1_obs)
    if t1z is None:
        return None

    Yz = np.empty_like(Y, dtype=np.float32)

    for i in range(len(Y)):
        z = zscore64(Y[i])
        if z is None:
            return None
        Yz[i] = z

    return dtw_batch_numba(
        t1z.astype(np.float32),
        Yz,
        penalty
    )

def xc_score(ev, cp):
    ev=zscore64(ev)
    cp=zscore64(cp)
    corr = np.correlate(ev, cp, mode="full")
    norm = np.sqrt(np.sum(cp ** 2) * np.sum(ev ** 2))
    return float(np.max(corr / norm)) if norm > 0 else 0.0  

def is_mismatch(t1, t2, q_low=0.05, q_high=0.95, scale_tolerance=4):
    q1_low, q1_high = np.quantile(t1, [q_low, q_high])
    q2_low, q2_high = np.quantile(t2, [q_low, q_high])
    

    range1 = q1_high - q1_low
    range2 = q2_high - q2_low
    if range1 == 0 or range2 == 0:
        return True
    scale_ratio = max(range1, range2) / min(range1, range2)
    if scale_ratio > scale_tolerance:
        return True  
    return q1_high < q2_low or q2_high < q1_low

def zscore64(x):
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    if s == 0 or not np.isfinite(s):
        return None
    z = (x - x.mean()) / s
    if not np.all(np.isfinite(z)):
        return None
    return z



