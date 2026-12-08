# KODER odour complaints – Çorlu (Tekirdağ, Türkiye)

Code and data for the manuscript *Crowdsourced odour complaints, nocturnal stability and an upwind industrial corridor: five years of citizen reports and trajectory-based source attribution in Çorlu, Türkiye* (Saygılı & Özkal, under review).

## Contents
- `code/` – analysis scripts (Python 3.11; pandas, statsmodels, scikit-learn, NumPy, SciPy, Matplotlib). Comments are in Turkish.
- `data/complaints_masked_coarsened.csv` – 6,336 KODER complaints (Oct 2020 – Oct 2025). User names are pseudonymised IDs; coordinates are rounded to 0.01° (~1 km) to protect residents' locations. `coord_rescaled` flags coordinates whose decimal point was restored heuristically.
- `data/era5_corlu.json`, `data/era5_grid.json` – ERA5 hourly fields (Open-Meteo ERA5 archive) for Çorlu and a 3×4 grid (41.0–41.5 N, 27.5–28.25 E).
- `data/osm_sanayi.json` – industrial, wastewater and landfill polygons, © OpenStreetMap contributors (ODbL).
- `data/station/` – Çorlu airport (17054, LTBU) hourly observations from the NOAA Integrated Surface Database.

GDAS1 files and HYSPLIT are available from NOAA ARL.

## Running
Scripts expect `veri/User ID Masking Data.xlsx` (exact coordinates, not shared) next to them; to run with the shared file, read `data/complaints_masked_coarsened.csv` instead. Because trajectories start from coarsened coordinates, facility-level results differ slightly from the paper.

Order: `analiz.py`, `osb.py`, `ek_analiz.py`, `duyarlilik.py`, `geri_yorunge.py` (10m, 100m), `hysplit_calistir.py`, `dogrulama.py`, `revizyon.py`, `koridor_testi.py`. English figures: `python fig_en.py <script>.py`.
