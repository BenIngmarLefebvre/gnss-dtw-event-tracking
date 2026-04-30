import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import holoviews as hv
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def slice_arrays(row, station_df):
    ts = station_df.loc[row["start"]:row["end"]]
    return pd.Series({
        "Wet Grad. N (mm)": ts["Wet Grad. N (mm)"].to_numpy(),
        "Wet Grad. E (mm)": ts["Wet Grad. E (mm)"].to_numpy(),
        "anomaly": ts["anomaly"].to_numpy(),
        "ts_index": ts.index.to_numpy(),
    })


def find_and_select_events(event_ts,event_detect_col,event_selection_col,event_quantile):
    "detect events in a ts and selects largest by quantile"
    events_df = int_pos_areas(event_ts[event_detect_col])  
    events_df["norm_sum"] = (
        events_df["sum"] /
        events_df["duration"].dt.total_seconds()
    )

    # Threshold by quantile on chosen event_selection_col
    event_threshold = events_df[event_selection_col].quantile(event_quantile)
    top_events = events_df[events_df[event_selection_col] >= event_threshold].copy()

    top_events = top_events.reset_index(drop=True)
    top_events["start"] = pd.to_datetime(top_events["start"])
    top_events["end"]   = pd.to_datetime(top_events["end"])#
    return(top_events)



def int_pos_areas(series):
    positive = series > 0

    starts = positive & ~positive.shift(1, fill_value=False)
    ends   = ~positive & positive.shift(1, fill_value=False)

    start_times = series.index[starts]
    end_times   = series.index[ends]

    events = []
    for start, end in zip(start_times, end_times):
        segment = series.loc[start:end]

        pos_segment = segment[segment > 0]

        total = pos_segment.sum()
        max_val = pos_segment.max()
        max_time = pos_segment.idxmax()

        midpoint = start + (end - start) / 2

        events.append({
            "start": start,
            "end": end,
            "midpoint": midpoint,
            "duration": end - start,
            "sum": total,
            "max": max_val,
            "max_time": max_time
        })

    events_df = pd.DataFrame(events)
    return events_df


def station_kde_pdf(
    all_events,
    station,
    time_col,
    x,
    bw_method="scott",
    normalize=True,
):
    """cals the probability density of the given timestamps """
    t = all_events.loc[all_events["station"] == station, time_col].dropna()
    hours = (t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600).to_numpy(dtype=float)


    kde = gaussian_kde(hours, bw_method=bw_method)
    y = kde(x)

    if normalize:
        area = np.trapezoid(y, x)
        if area > 0:
            y = y / area

    return x,y



def cluster_from_pdfs(
    pdfs: dict,
    k: int,
    height_map: dict | None = None,
    scale: bool = True,
    kmeans_n_init: int = 20,
    random_state: int = 0,
):   
    stations = []
    rows = []

    for st, y in pdfs.items():
        if y is None:
            continue
        stations.append(st)
        rows.append(y)

    X = np.vstack(rows)

    if scale:
        X_used = StandardScaler().fit_transform(X)
    else:
        X_used = X

    km = KMeans(n_clusters=k, n_init=kmeans_n_init, random_state=random_state)
    labels = km.fit_predict(X_used)

    meta = pd.DataFrame({
        "station": stations,
        "cluster": labels,
    })

    if height_map is not None:
        meta["height_m"] = meta["station"].map(height_map)

        # --- compute height stats BEFORE relabeling ---
        height_stats = (
            meta.groupby("cluster")["height_m"]
            .agg(["count", "mean", "std", "min", "median", "max"])
        )

        # --- sort clusters by mean height ---
        order = height_stats["mean"].sort_values().index.to_numpy()

        # --- mapping old → new cluster id ---
        cluster_map = {old: new for new, old in enumerate(order)}

        # --- relabel meta ---
        meta["cluster"] = meta["cluster"].map(cluster_map)

        # --- reorder height stats ---
        height_stats = height_stats.loc[order].reset_index(drop=True)

        # --- reorder centroids ---
        km.cluster_centers_ = km.cluster_centers_[order]

    else:
        height_stats = None

    stats = {
        "inertia": km.inertia_,
        "silhouette": silhouette_score(X_used, labels) if k > 1 else np.nan,
        "height_stats": height_stats,
        "model": km,
    }

    return meta, stats




########################plots


def elbow_figure_from_inertias(inertias, k_sel=3):
    ks = range(1, len(inertias) + 1)

    fig, ax = plt.subplots()
    ax.plot(ks, inertias, marker="o", label="Inertia")
    ax.axvline(k_sel, linestyle="--", color="red", label="Selected number of clusters")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_title("Elbow-Method")
    ax.set_xticks(ks)
    ax.legend()
    fig.tight_layout()

    return fig



def make_height_to_color(height_map, cmap="viridis"):
    heights = np.array(list(height_map.values()), dtype=float)
    vmin, vmax = np.nanmin(heights), np.nanmax(heights)

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap)

    def height_to_color(h):
        if not np.isfinite(h):
            return "#999999"  # fallback
        return mcolors.to_hex(cm(norm(h)))

    return height_to_color


def pdfs_to_overlay(
    pdfs: dict,
    x: np.ndarray,
    height_map: dict,
    line_width: int = 2,
    alpha: float = 0.8,
    cmap: str = "viridis",
):
    curves = []
    n = len(x)

    height_to_color = make_height_to_color(height_map, cmap=cmap)

    for station, y in pdfs.items():
        if y is None:
            continue

        y = np.asarray(y)
        if len(y) != n:
            raise ValueError(f"Length mismatch for {station}")

        h = float(height_map.get(station, np.nan))
        color = height_to_color(h)

        data = {
            "hour": x,
            "density": y,
            "station": [station] * n,
            "height_m": [h] * n,
        }

        c = hv.Curve(data, kdims="hour", vdims=["density", "station", "height_m"]).opts(
            color=color,
            line_width=line_width,
            alpha=alpha,
            tools=["hover"],
        )
        curves.append(c)

    overlay = hv.Overlay(curves).opts(xlabel="Hour", ylabel="Density")


    heights = np.array(list(height_map.values()), dtype=float)
    m = len(heights)

    dummy = hv.Scatter(
        {
            "hour": np.full(m, np.nan),     
            "density": np.full(m, np.nan),   
            "height_m": heights,             
        },
        kdims="hour",
        vdims=["density", "height_m"],
    ).opts(
        color="height_m",
        cmap=cmap,
        colorbar=True,
        size=0.001,
        alpha=0.0,
        tools=[],
    )

    return overlay * dummy

def hv_cluster_height_errorbars(
    stats: dict,
    title: str = "Mittlere Stationshöhe pro Cluster (± SEM)",
    xlabel: str = "Cluster",
    ylabel: str = "Höhe (m)",
    add_hover: bool = True,
    point_size: int = 8,
):
    cluster_height_stats = stats["height_stats"]

    means = cluster_height_stats["mean"]
    stds = cluster_height_stats["std"]
    counts = cluster_height_stats["count"]
    sems = stds / np.sqrt(counts)

    df_hv = pd.DataFrame({
        "cluster": means.index.to_numpy(),
        "mean_height": means.values,
        "sem": sems.values,
        "count": counts.values,
    })

    points = hv.Scatter(df_hv, kdims="cluster", vdims=["mean_height", "sem", "count"]).opts(
        size=point_size,
        tools=["hover"] if add_hover else [],
    )

    errors = hv.ErrorBars(df_hv, kdims="cluster", vdims=["mean_height", "sem"])

    return (errors * points).opts(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        xticks=df_hv["cluster"].tolist()
    )