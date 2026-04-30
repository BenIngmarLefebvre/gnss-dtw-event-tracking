from pathlib import Path
import ast
import pickle

# Scientific / numerical
import numpy as np
import pandas as pd
import geopandas as gpd

# Visualization
import holoviews as hv
import hvplot.pandas
import geoviews as gv
import matplotlib.pyplot as plt
from bokeh.models import HoverTool
from holoviews import dim

from bokeh.plotting import figure
from bokeh.models import ColumnDataSource, LabelSet, Range1d

# Dashboard
import panel as pn

# Project modules
from dtw_numba import *
from data_handling import *
from event_detection import *



# Activate HoloViews backend
hv.extension("bokeh")
hv.opts.defaults(hv.opts.Curve(shared_axes=False))

def plot_compare(self, col):

    curves = []

    for _, row in self.iterrows():

        station_name = row["compare_station"]

        ts = row["timeseries"][col]

        curve = hv.Curve(
            (ts.index, ts.values),
            "time",
            col,
            label=station_name
        )

        curves.append(curve)

    eventt = col.replace("compare", "event")

    ts_event = row["timeseries"][eventt]

    event_curve = hv.Curve(
        (ts_event.index, ts_event.values),
        "time",
        eventt,
        label=row["event_station"]
    ).opts(line_dash="dashed", line_width=4)

    curves.append(event_curve)

    overlay = hv.Overlay(curves).opts(
        legend_position="right",
        width=700,
        height=400,
        xlabel="Time",
        ylabel=col
    )

    if "event_station" in self.columns:
        title = f"{self['event_station'].iloc[0]} {row['start']}"
        overlay = overlay.opts(title=title)

    return overlay

def make_connection_plots(station, sig_events, gdf):

    sel = sig_events[sig_events["event_station"] == station]

    top = (
        sel.groupby("start")
        .size()
        .reset_index(name="n_connected")
        .sort_values("n_connected", ascending=False)
        .head(10)
    )

    plots = []

    for start_time in top["start"]:

        event = sel[sel["start"] == start_time]

        map_plot = plot_station_connections(event, gdf)
        ts_plot = timeline_col(event)
        plots.append(
            pn.Row(
                pn.panel(map_plot, linked_axes=False),
                pn.panel(ts_plot, linked_axes=False),
            )
        )

    return pn.Column(*plots, sizing_mode="stretch_width")


def timeline_col(dataset):
    p1=station_timeline(dataset,shift_col="max_dist")
    p2=station_timeline(dataset,shift_col="median_shift")
    p3=station_timeline(dataset,shift_col="weighted_median")
    p4=dataset.plot_compare(col="anomaly_compare_station")
    return pn.Column(p4, p1, p2, p3)






def plot_station_connections(sel_events, gdf):

    coord = gdf.set_index("Station")[["lat_dd", "lon_dd"]]

    paths = []
    shifts = sel_events["weighted_median"].values

    max_abs = np.nanmax(np.abs(shifts))

    for _, row in sel_events.iterrows():

        s1 = row["event_station"]
        s2 = row["compare_station"]

        if s1 not in coord.index or s2 not in coord.index:
            continue

        lon1, lat1 = coord.loc[s1, ["lon_dd", "lat_dd"]]
        lon2, lat2 = coord.loc[s2, ["lon_dd", "lat_dd"]]

        df = pd.DataFrame({
            "lon": [lon1, lon2],
            "lat": [lat1, lat2],
            "shift": [row["weighted_median"]] * 2
        })

        paths.append(df)

    path = gv.Path(
        paths,
        kdims=["lon", "lat"],
        vdims=["shift"]
    ).opts(
        color=dim("shift"),
        cmap="coolwarm",
        clim=(-max_abs, max_abs),
        line_width=3,
        colorbar=True,
        width=600,
        height=600
    )

    # stations involved
    connected = set(sel_events["event_station"]).union(
        set(sel_events["compare_station"])
    )

    stations = gdf[gdf["Station"].isin(connected)]

    points = gv.Points(
        stations,
        kdims=["lon_dd", "lat_dd"],
        vdims=["Station"]
    ).opts(
        color="black",
        size=8,
        tools=["hover"]
    )

    # event station
    event_station = sel_events["event_station"].iloc[0]
    ev = stations[stations["Station"] == event_station]

    event_point = gv.Points(
        ev,
        kdims=["lon_dd", "lat_dd"],
        vdims=["Station"]
    ).opts(
        color="red",
        size=15,
        marker="star"
    )

    tiles = gv.tile_sources.EsriWorldHillshade

    return (tiles * path * points * event_point).opts(
        title=f"{event_station} {sel_events.iloc[0]['start']}"
    )





def station_timeline(df, shift_col="weighted_median"):

    df_sorted = df.sort_values(shift_col)
    event_station = df_sorted["event_station"].iloc[0]

    timeline = pd.DataFrame({
        "station": [event_station] + df_sorted["compare_station"].tolist(),
        "shift": [0] + df_sorted[shift_col].tolist(),
        "y": 0
    })

    xmin = timeline["shift"].min()
    xmax = timeline["shift"].max()
    margin = max((xmax - xmin) * 0.1, 1)

    source = ColumnDataSource(timeline)

    p = figure(
        width=550,
        height=110,
        x_range=Range1d(xmin - margin, xmax + margin),  # <- unique range
        y_range=Range1d(-0.3, 0.5),                     # <- unique range
        toolbar_location=None,
        title=shift_col,
    )

    p.line(timeline["shift"], timeline["y"], line_width=2, color="black")

    # event station
    p.scatter(
        x=[timeline["shift"].iloc[0]],
        y=[0],
        size=16,
        marker="star",
        color="red"
    )

    # other stations
    p.scatter(
        x=timeline["shift"].iloc[1:],
        y=[0]*(len(timeline)-1),
        size=8,
        color="navy"
    )

    labels = LabelSet(
        x="shift",
        y=0.12,
        text="station",
        source=source,
        text_align="center"
    )

    p.add_layout(labels)

    p.yaxis.visible = False
    p.xaxis.axis_label = "Indices after event"

    return p


def plot_station_map(
    csv_path,
    lat_col="Latitude",
    lon_col="Longitude",
    popup_cols=["Station", "Height (m)", "Source", "Analysis Centre"],
    color_col="Analysis Centre",
    tiles="OpenTopoMap"
):
    """
    Reads a GNSS station list CSV with DMS coordinates and plots them on an interactive map.
    """

    def dms_to_dd(dms_str):
        if pd.isna(dms_str):
            return None

        # Normalize Unicode symbols
        s = (
            dms_str.replace("′", "'")
                   .replace("’", "'")
                   .replace("″", '"')
        )

        # Extract numbers
        match = re.match(r"(\d+)°(\d+)'([\d.]+)\"([NSEW])", s)

        if not match:
            raise ValueError(f"Invalid DMS format: {dms_str}")

        deg, min_, sec, direction = match.groups()

        dd = float(deg) + float(min_) / 60 + float(sec) / 3600

        if direction in ("S", "W"):
            dd *= -1

        return dd


    df = pd.read_csv(csv_path)

 
    df["lat_dd"] = df[lat_col].apply(dms_to_dd)
    df["lon_dd"] = df[lon_col].apply(dms_to_dd)


    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(
            df["lon_dd"],
            df["lat_dd"]
        ),
        crs="EPSG:4326"
    )


    m = gdf.explore(
        column=color_col,
        popup=popup_cols,
        tooltip="Station",
        cmap="tab10",
        legend=True,
        tiles=tiles,
        marker_kwds=dict(radius=6, fill=True)
    )

    return m, gdf


def station_click_list_map(
    gdf,
    station_col="Station",
    color_col="Analysis Centre",
    popup_cols=("Station", "Height (m)", "Source", "Analysis Centre"),
    tiles="OpenTopoMap",
):
    stations = sorted([s for s in gdf[station_col].dropna().unique()])

    # UI
    dd = widgets.Dropdown(
        options=stations,
        description="Station:",
        layout=widgets.Layout(width="420px"),
    )
    out = widgets.Output()

    # Karten-Renderer
    def render_map(selected=None):
        center = [gdf.geometry.y.mean(), gdf.geometry.x.mean()]
        m = folium.Map(location=center, zoom_start=6, tiles=tiles)
        for _, row in gdf.iterrows():
            st = row.get(station_col)
            lat = row.geometry.y
            lon = row.geometry.x

            popup_html = "<br>".join([f"<b>{c}</b>: {row.get(c,'')}" for c in popup_cols])
            is_sel = (selected is not None and st == selected)

            folium.CircleMarker(
                location=[lat, lon],
                radius=9 if is_sel else 5,
                weight=3 if is_sel else 1,
                color="#ff0000" if is_sel else "#333333",
                fill=True,
                fill_opacity=0.9 if is_sel else 0.6,
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=str(st),
            ).add_to(m)

        if selected is not None:
            row = gdf.loc[gdf[station_col] == selected].iloc[0]
            m.location = [row.geometry.y, row.geometry.x]
        return m

    with out:
        out.clear_output()
        display(render_map(selected=None))

    # Callback
    def on_change(change):
        if change["name"] == "value":
            with out:
                out.clear_output()
                display(render_map(selected=change["new"]))

    dd.observe(on_change)

    ui = widgets.VBox([dd, out])
    return ui

def plot_dtw_matrix_and_series(D, x, y, COLORS,path=None):
    L1 = len(x)
    L2 = len(y)

    fig = plt.figure(figsize=(7, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2])


    # --- Top: time series ---
    ax_ts = fig.add_subplot(gs[0])

    ax_ts.plot(x, linewidth=2, color=COLORS["x"], label="Event")
    ax_ts.plot(y, linestyle="--", linewidth=2, color=COLORS["y"], label="Comparison")

    ax_ts.set_ylabel("Value")
    ax_ts.legend()
    ax_ts.grid(True, alpha=0.3)

    # remove padding
    ax_ts.margins(x=0)

    # --- Bottom: DTW matrix ---
    ax = fig.add_subplot(gs[1])

    D_inner = D[1:, 1:]

    im = ax.imshow(
        D_inner,
        origin="upper",
        cmap=COLORS["cmap"],
        aspect="auto"
    )

    # colorbar (clean)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cumulative cost")

    # ticks (simplified → cleaner)
    ax.set_xticks(np.linspace(0, L2-1, min(L2, 6), dtype=int))
    ax.set_yticks(np.linspace(0, L1-1, min(L1, 6), dtype=int))

    ax.set_xlabel("Index (comparison)")
    ax.set_ylabel("Index (event)")
    ax.set_title("DTW cost matrix")

    # grid (light, consistent)
    ax.grid(False)

    # --- Path ---
    if path is not None:
        pi = [ij[0] for ij in path]
        pj = [ij[1] for ij in path]

        ax.plot(
            pj,
            pi,
            color=COLORS["path"],
            linewidth=2,
            marker="o",
            markersize=3,
            alpha=0.9
        )

    plt.tight_layout()
    return fig