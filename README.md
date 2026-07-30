# Online Learning for Multi-City Weather Prediction

Course project for **Machine Learning 2** (Online / Stream Learning, 2025–2026).  
Predicts hourly temperature across many cities with models that update as new data arrives, and compares batch vs streaming approaches under concept drift.

**Notebook:** [`ml2_streaming_project.ipynb`](ml2_streaming_project.ipynb)

---

## Problem

Build a **global** temperature regressor that:

- learns from **all cities in one model** (`city` is a categorical feature),
- processes observations in **chronological order** (stream simulation),
- stays useful as weather patterns shift across seasons and regions (**concept drift**).

**Target:** `temperature` (°C)  
**Metrics:** MAE, RMSE, R²

---

## Dataset (not included in this repo)

The raw weather CSVs are **not** uploaded to GitHub (size / license). Download them yourself before running the notebook.

| Item | Detail |
|------|--------|
| **Name** | Historical Hourly Weather Data |
| **Source** | [Kaggle – selfishgene/historical-hourly-weather-data](https://www.kaggle.com/selfishgene/historical-hourly-weather-data) |
| **Content** | Hourly measurements for **36 cities** over several years |
| **Variables** | humidity, pressure, temperature (Kelvin), weather description, wind direction, wind speed, city geo-attributes |

### Files used

Place these files in a local `data/` folder at the project root:

```
data/
├── city_attributes.csv
├── humidity.csv
├── pressure.csv
├── temperature.csv
├── weather_description.csv
├── wind_direction.csv
└── wind_speed.csv
```

### How to download

1. Open the [Kaggle dataset page](https://www.kaggle.com/selfishgene/historical-hourly-weather-data).
2. Sign in to Kaggle and click **Download**.
3. Unzip the archive into `data/` so the CSV paths above match what the notebook expects (`DATA_DIR = Path("data")`).

Optional (Kaggle CLI):

```bash
kaggle datasets download -d selfishgene/historical-hourly-weather-data -p data --unzip
```

---

## What this project covers

1. **Problem definition** — regression task, global multi-city model, drift expectations, metrics.
2. **Data preparation** — wide → long reshape, merges, stream-safe temperature imputation (city-wise LOCF), Kelvin → Celsius, temporal / cyclical features, rare-category grouping.
3. **Offline (batch) baselines** — chronological 80/20 split; Linear Regression, Random Forest, Gradient Boosting (scikit-learn); monthly test metrics.
4. **Online (stream) learning** — River pipelines with prequential evaluation:
   - `LinearRegression`
   - `HoeffdingTreeRegressor`
   - `HoeffdingAdaptiveTreeRegressor`
5. **Concept drift** — ADWIN and Page-Hinkley on absolute prediction error; event timelines and monthly drift summaries.
6. **Comparison** — offline test MAE vs online cumulative MAE, plus diagnostic plots.

---

## Tech stack

- Python 3.11+
- [River](https://riverml.xyz/) — stream learning & drift detectors  
- scikit-learn — batch baselines  
- pandas, NumPy, Matplotlib  

---

## How to run

```bash
# create / activate your environment, then:
pip install river scikit-learn pandas numpy matplotlib

# download the dataset into ./data (see above), then open and run:
jupyter notebook ml2_streaming_project.ipynb
```

In the streaming section, set `DEBUG_MODE = True` for a short dry run, or `False` for the full ~1.6M-row stream (slower).

---

## Highlights (full-stream run)

| Setting | Model | MAE (°C) | R² |
|---------|--------|----------|-----|
| Online | LinearRegression | ~1.88 | ~0.94 |
| Online | HoeffdingAdaptiveTreeRegressor | ~2.17 | ~0.90 |
| Online | HoeffdingTreeRegressor | ~4.68 | ~0.59 |
| Offline | RandomForest / GradientBoosting | ~3.1–3.2 (test) | ~0.82 |

Online linear and adaptive-tree models adapt continuously; batch ensembles are strong on a fixed hold-out but do not update after training. Drift detectors fire throughout the timeline, consistent with seasonal / geographic non-stationarity.

---

## Repository layout

```
├── ml2_streaming_project.ipynb   # main deliverable
├── README.md
├── .gitignore                    # ignores data/ and checkpoints
└── data/                         # local only — not in git
```

---

## Author

Azaliia Agisheva — Machine Learning 2 lab practice (Online Learning).
