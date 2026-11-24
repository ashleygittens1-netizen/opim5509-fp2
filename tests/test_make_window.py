"""Rule 4: the notebook's windows and the cloud's make_window must be identical.

Run from the project folder:
    .venv/bin/python opim5509-fp2/tests/test_make_window.py

What it does:
  1. Pulls calendar_features, the scaling card, split_window and make_window out of the NOTEBOOK file itself
     (so it always tests the notebook as it is saved, not a copy).
  2. Imports make_window and calendar_features from the CLOUD function (energy-forecasting-dl fork).
  3. For random issue hours in 2025 and 2026, checks that
        cloud make_window == notebook make_window == notebook split_window (the training windows)
     for the card the live model uses.
  4. Checks the cloud's low/expected/high (np.quantile hazen on 3 sorted numbers) == the notebook's np.sort.
"""
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent                       # deep-learning-final-project/
NOTEBOOK = HERE.parent / "Gittens_FP2_Probabilistic_LSTM.ipynb"
CLOUD_DIR = PROJECT / "energy-forecasting-dl" / "cloud_function" / "forecast-24h-dl"
DATA = PROJECT / "data" / "bdl_ct_load_hourly_2023_2026.csv"
N_HOURS = 100                                      # random issue hours per year


def notebook_namespace():
    """Execute only the notebook cells that DEFINE the window pipeline (no training, no plots)."""
    cells = ["".join(c["source"]) for c in json.load(open(NOTEBOOK))["cells"] if c["cell_type"] == "code"]

    def cell_with(marker):
        hits = [c for c in cells if marker in c]
        assert hits, "notebook cell not found: " + marker
        return hits[0]

    ns = {"SETTINGS": {"seed": 5509, "lookback_hours": 168, "horizon_hours": 24}}
    exec("import json, time\nimport numpy as np\nimport pandas as pd\n"
         "from pandas.tseries.holiday import USFederalHolidayCalendar", ns)
    df = pd.read_csv(DATA, parse_dates=["hour_utc"]).set_index("hour_utc").sort_index()
    ns["df"] = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    exec(cell_with("def calendar_features"), ns)                       # Part 3: columns + calendar
    ns["calendar_source"] = cell_with("def calendar_features")
    exec(cell_with("train_years = df.loc").replace("table.head()", ""), ns)   # Part 3: card + scaled table
    exec(cell_with("def split_window"), ns)                            # Part 3: training windows
    exec(cell_with("def make_window").split("# ---- The check ----")[0], ns)  # Part 3: make_window only
    return ns


def cloud_module():
    """Import the cloud main.py without Google Cloud or Keras installed (make_window uses neither)."""
    for name in ["google", "google.cloud", "google.cloud.storage", "keras"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["google.cloud"].storage = sys.modules["google.cloud.storage"]
    sys.path.insert(0, str(CLOUD_DIR))
    import main as cloud
    return cloud


def main():
    nb = notebook_namespace()
    cloud = cloud_module()
    card, table, df = nb["card"], nb["table"], nb["df"]
    lookback, horizon = card["lookback_hours"], card["horizon_hours"]

    # 1. calendar_features and the weather list are the same code
    nb_source = "def calendar_features" + nb["calendar_source"].split("def calendar_features", 1)[1]
    assert inspect.getsource(cloud.calendar_features).strip() == nb_source.strip(), \
        "calendar_features differs between notebook and cloud"
    assert cloud.WEATHER == nb["WEATHER"], "WEATHER list differs"
    print("calendar_features: identical source | WEATHER: identical")

    # 2. windows, for random issue hours in 2025 (validation) and 2026 (test)
    load, weather = df["load_mw"], df[nb["WEATHER"]]
    rng = np.random.default_rng(5509)
    for year, block in [("2025", table.loc["2025-01-01":"2025-12-31"]), ("2026", table.loc["2026-01-01":])]:
        X, _, issue_hours = nb["split_window"](block, lookback, horizon)
        worst = 0.0
        for k in rng.choice(len(X), N_HOURS, replace=False):
            w_cloud = cloud.make_window(issue_hours[k], load, weather, card)
            w_nb = nb["make_window"](issue_hours[k], load, weather, card)
            assert w_cloud.shape == (lookback + horizon, len(card["columns"])), w_cloud.shape
            assert np.array_equal(w_cloud, w_nb), f"cloud != notebook make_window at {issue_hours[k]}"
            assert np.allclose(w_cloud, X[k], atol=1e-5), f"cloud make_window != split_window at {issue_hours[k]}"
            worst = max(worst, float(np.abs(w_cloud - X[k]).max()))
        print(f"{year}: {N_HOURS} random issue hours | cloud make_window == notebook make_window (exact) "
              f"== split_window (max diff {worst:.1e}, float32 rounding)")

    # 3. the cloud's low/expected/high for a 3-percentile model == the notebook's sort
    for _ in range(50):
        one_forecast = rng.normal(size=(1, 24, 3))                         # (runs=1, 24 hours, 3 percentiles)
        piles = cloud.predict_piles({"load_std": 1.0, "load_mean": 0.0}, one_forecast, medians_only=False)
        lo_c, mid_c, hi_c = cloud.low_expected_high(piles)
        srt = np.sort(one_forecast[0], axis=-1)
        assert np.allclose(lo_c, srt[:, 0]) and np.allclose(mid_c, srt[:, 1]) and np.allclose(hi_c, srt[:, 2])
    print("cloud low/expected/high (hazen quantiles of 3 sorted values) == notebook np.sort")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
