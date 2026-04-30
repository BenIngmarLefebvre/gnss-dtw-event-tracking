from itertools import combinations
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment


def estimate_duplication_rate(sig_events):
    df = sig_events.copy()
    df["start"] = pd.to_datetime(df["start"])
    df["end"]   = pd.to_datetime(df["end"])
    df["station_1"] = np.minimum(df["event_station"], df["compare_station"])
    df["station_2"] = np.maximum(df["event_station"], df["compare_station"])

    fwd = df[df["event_station"] == df["station_1"]]
    rev = df[df["event_station"] == df["station_2"]]

    n_total = 0
    n_overlap = 0

    for (s1, s2), rev_g in rev.groupby(["station_1", "station_2"]):
        fwd_g = fwd[(fwd["station_1"] == s1) & (fwd["station_2"] == s2)]
        if fwd_g.empty:
            continue
        for _, rev_row in rev_g.iterrows():
            n_total += 1
            overlaps = (
                (fwd_g["start"] <= rev_row["start"]) &
                (rev_row["start"] <= fwd_g["end"])
            ) | (
                (rev_row["start"] <= fwd_g["start"]) &
                (fwd_g["start"] <= rev_row["end"])
            )
            if overlaps.any():
                n_overlap += 1

    return n_overlap / n_total if n_total > 0 else 0


def build_undirected_event_network(sig_events, overlap_df, min_years=2, min_events=10):
    counts = sig_events.copy()
    counts["station_1"] = np.minimum(counts["event_station"], counts["compare_station"])
    counts["station_2"] = np.maximum(counts["event_station"], counts["compare_station"])

    event_counts = (
        counts.groupby(["station_1", "station_2"])
        .size()
        .reset_index(name="n_events")
    )

    overlap_canon = overlap_df.copy()
    overlap_canon["station_1"] = np.minimum(overlap_canon["station_1"], overlap_canon["station_2"])
    overlap_canon["station_2"] = np.maximum(overlap_canon["station_1"], overlap_canon["station_2"])
    overlap_canon = (
        overlap_canon.groupby(["station_1", "station_2"])["overlap_days"]
        .max()
        .reset_index()
    )

    df = overlap_canon[overlap_canon["overlap_days"] >= 365.25 * min_years].copy()
    df = df.merge(event_counts, on=["station_1", "station_2"], how="left")
    df["n_events"] = df["n_events"].fillna(0)
    df["events_per_year"] = df["n_events"] / (df["overlap_days"] / 365.25)
    df = df[df["n_events"] > min_events]

    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_edge(row["station_1"], row["station_2"], weight=row["events_per_year"])

    return G, df


def louvain_cluster_network(G, station_geo, seed=42):
    from networkx.algorithms.community import louvain_partitions

    partitions = list(louvain_partitions(G, weight="weight", seed=seed))
    best_partition = partitions[-1]

    clusters = pd.DataFrame([
        {"station": node, "cluster": i}
        for i, community in enumerate(best_partition)
        for node in community
    ])

    cluster_map = dict(zip(clusters["station"], clusters["cluster"]))
    lat_map = dict(zip(station_geo["Station"], station_geo["lat_dd"]))
    lon_map = dict(zip(station_geo["Station"], station_geo["lon_dd"]))

    nx.set_node_attributes(G, cluster_map, "cluster")
    nx.set_node_attributes(G, lat_map, "lat")
    nx.set_node_attributes(G, lon_map, "lon")

    return G, clusters


def add_dominant_direction(G_und, sig_events):
    fwd = (
        sig_events.groupby(["event_station", "compare_station"])["weighted_median"]
        .median()
        .reset_index()
        .rename(columns={"event_station": "station_1", "compare_station": "station_2",
                         "weighted_median": "median_shift"})
    )
    rev = fwd.rename(columns={"station_1": "station_2", "station_2": "station_1"}).copy()
    rev["median_shift"] = -rev["median_shift"]

    shift_combined = (
        pd.concat([fwd, rev])
        .groupby(["station_1", "station_2"])["median_shift"]
        .median()
        .reset_index()
    )

    shift_lookup = {
        (row["station_1"], row["station_2"]): row
        for _, row in shift_combined.iterrows()
    }

    G_dir = nx.DiGraph()
    for node, attrs in G_und.nodes(data=True):
        G_dir.add_node(node, **attrs)

    visited = set()
    for u, v, edge_data in G_und.edges(data=True):
        pair = tuple(sorted([u, v]))
        if pair in visited:
            continue
        visited.add(pair)

        row = shift_lookup.get((u, v))
        if row is None:
            row = shift_lookup.get((v, u))
        if row is None:
            continue

        shift = row["median_shift"]
        if shift > 0:
            G_dir.add_edge(u, v, weight=edge_data["weight"], median_shift=abs(shift))
        elif shift < 0:
            G_dir.add_edge(v, u, weight=edge_data["weight"], median_shift=abs(shift))

    return G_dir


def align_cluster_labels(clusters_ref, clusters_other):
    merged = clusters_ref.rename(columns={"cluster": "ref"}).merge(
        clusters_other.rename(columns={"cluster": "other"}),
        on="station"
    )
    ref_labels   = sorted(merged["ref"].unique())
    other_labels = sorted(merged["other"].unique())

    cost = np.zeros((len(ref_labels), len(other_labels)), dtype=int)
    for i, r in enumerate(ref_labels):
        for j, o in enumerate(other_labels):
            cost[i, j] = ((merged["ref"] == r) & (merged["other"] == o)).sum()

    row_ind, col_ind = linear_sum_assignment(-cost)
    label_map = {other_labels[col_ind[i]]: ref_labels[row_ind[i]] for i in range(len(row_ind))}

    aligned = clusters_other.copy()
    aligned["cluster"] = aligned["cluster"].map(label_map)
    return aligned