# GNSS-Based Extreme Weather Event Detection and Tracking
 
Code for the Master's thesis *"Detection and Tracking of Extreme Weather Events Using GNSS-Based Water Vapour Time Series Analysis"*, University of Potsdam, 2026.
 
## Overview
 
This repository implements a framework for detecting and tracking extreme integrated water vapour (IWV) events across a 23-station GNSS network in northwestern Argentina. Events are detected from anomalies in the IWV time series and matched between station pairs using Dynamic Time Warping (DTW). A directed network is reconstructed from the pairwise matches and clustered using the Louvain algorithm.
 

 
## Repository Structure
 
```
├── data/                     # Input data and processed outputs
├── notebooks/                # Jupyter notebooks for analysis and figures
│
├── correct_gap.py            # [script] Daily processing boundary jump correction
├── calc_anomaly.py           # [script] Seasonal and diurnal anomaly computation
├── dtw_all_run.py            # [script] Pairwise DTW event matching across all station pairs
├── download_era.py           # [script] ERA5 download: surface pressure, 10 m and 100 m wind components (u, v)
├── download_p.py             # [script] Surface pressure data download
│
├── data_handling.py          # Data loading and preprocessing utilities
├── dtw.py                    # DTW implementation
├── dtw_numba.py              # Numba-accelerated DTW
├── event_detection.py        # Event detection from anomaly time series
├── network.py                # Network reconstruction and Louvain clustering
├── process_results.py        # Post-processing of DTW results
├── visualisation.py          # Plotting utilities
├── artificial_manipulation.py  # Synthetic warping utilities
├── present_server.py         # Local server for interactive figures
 ```

## Workflow
 
The preprocessing and DTW matching steps are run as scripts. All subsequent analysis and figure generation is done in the corresponding notebooks.
 
1. **Gap correction** (`correct_gap.py`): Correct discontinuities at daily processing boundaries by distributing each jump linearly over the following day.
2. **Anomaly computation** (`calc_anomaly.py`): Remove the seasonal background (30-day Gaussian smoothing) and the diurnal cycle (median per time of day) to obtain the IWV anomaly.
3. **DTW matching** (`dtw_all_run.py`): Detect events from the anomaly time series and match them between all station pairs using DTW with Monte Carlo significance testing.
4. **Notebooks** (`notebooks/`): Network reconstruction, Louvain clustering, ERA5 comparison, and all figures.

## Data
 
The IWV time series (5-minute resolution, 2010–2022) were processed and published by [Antonoglou et al. (2022)](https://doi.org/10.3390/rs14215427) and are not included in this repository. ERA5 surface pressure data are available from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu).
 
## Requirements
 
Dependencies are managed with [uv](https://github.com/astral-sh/uv). To install:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```
 
 Core dependencies: `numpy`, `pandas`, `scipy`, `numba`, `networkx`, `scikit-learn`, `matplotlib`, `holoviews`, `hvplot`.
