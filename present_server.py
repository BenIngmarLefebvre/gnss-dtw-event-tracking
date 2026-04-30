from pathlib import Path
import pickle

import numpy as np
import pandas as pd

import holoviews as hv
import hvplot.pandas
import panel as pn

from event_detection import *
from visualisation import *
from process_results import *

hv.extension("bokeh")
pn.extension()

DATA_PATH = Path("data")
CACHE_FILE = DATA_PATH / "processed_events.pkl"
RUN=Path("data/results/anomaly_anomaly_0.9_penalty0.5_padding1h.pkl")

pd.DataFrame.plot_compare = plot_compare



def corr_fast(ts):
    x = ts["anomaly_event_station"].to_numpy()
    y = ts["anomaly_compare_station"].to_numpy()

    xm = x - x.mean()
    ym = y - y.mean()

    return (xm @ ym) / np.sqrt((xm @ xm) * (ym @ ym))



@pn.cache
def load_data():

    if CACHE_FILE.exists():
        with open(CACHE_FILE, "rb") as f:
            events_by_station, gdf = pickle.load(f)
        return events_by_station, gdf

    print("Processing data...")

    # map
    _, gdf = plot_station_map(DATA_PATH / "stations.csv")

    # load events
    events = pd.read_pickle(RUN)

    sig_events = events.query("p_value < 0.05").copy()

    # distances
    dists = get_dists(DATA_PATH / "stations.csv")

    sig_events = sig_events.merge(
        dists,
        left_on=["event_station", "compare_station"],
        right_on=["station_1", "station_2"],
        how="left"
    ).drop(columns=["station_1", "station_2"])

    # filters
    sig_events = sig_events.query("duration < @pd.Timedelta('2d')")
    sig_events = sig_events.query("Distance_km < 100")


    sig_events["event_station"] = sig_events["event_station"].astype("category")
    sig_events["compare_station"] = sig_events["compare_station"].astype("category")

    # fast correlation
    sig_events["corr_coeff"] = sig_events["timeseries"].map(corr_fast)

    # group by station (big UI speedup)
    events_by_station = {
        station: df for station, df in sig_events.groupby("event_station")
    }

    # cache to disk
    with open(CACHE_FILE, "wb") as f:
        pickle.dump((events_by_station, gdf), f)

    return events_by_station, gdf


def connection_plots(station, events_by_station, gdf):

    df = events_by_station.get(station)

    if df is None or len(df) == 0:
        return pn.pane.Markdown("No events found")

    return make_connection_plots(
        station,
        sig_events=df,
        gdf=gdf,
    )



def build_dashboard():

    events_by_station, gdf = load_data()

    stations = sorted(events_by_station.keys())

    station_select = pn.widgets.Select(
        name="Station",
        options=stations,
        value=stations[0],
    )

    plots = pn.bind(
        connection_plots,
        station_select,
        events_by_station=events_by_station,
        gdf=gdf,
    )

    return pn.Column(
        "# Station Event Viewer",
        station_select,
        plots,
        sizing_mode="stretch_width",
    )



dashboard = build_dashboard()
dashboard.servable()

if __name__ == "__main__":
    pn.serve(dashboard, port=8080, show=True)