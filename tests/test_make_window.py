"""Rule 4: the notebook's windows and the cloud's make_window must be identical, for the OLD card (the live model,
14 columns) AND the NEW card (Part 10.10, 18 columns).

Run from the project folder:
    .venv/bin/python opim5509-fp2/tests/test_make_window.py

What it checks:
  1. The feature block between the '>>> shared' and '<<< end' markers is the SAME TEXT in the notebook (Part 10.10)
     and in the cloud's main.py (energy-forecasting-dl fork).
  2. Old card: the cloud make_window == Part 3's make_window == Part 3's split_window (the live model's training
     windows), for random 2025 and 2026 issue hours. Plus: the original 8 calendar columns are unchanged, every hour.
  3. New card: the cloud make_window == Part 10.10's make_window == split_window_v2 on the 18-column table.
  4. The cloud's low/expected/high (np.quantile hazen on 3 sorted numbers) == the notebook's np.sort.
"""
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
N_HOURS = 100                                      # random issue hours per year and card
START, END = "# >>> shared with the notebook", "# <<< end of the block shared with the notebook <<<"


def code_cells():
    return ["".join(c["source"]) for c in json.load(open(NOTEBOOK))["cells"] if c["cell_type"] == "code"]


def cell_with(marker):
    hits = [c for c in code_cells() if marker in c]
    assert hits, "notebook cell not found: " + marker
    return hits[0]


def shared_block(text):
    return text[text.index(START):text.index(END) + len(END)]


def notebook_namespace():
    """Execute only the notebook cells that DEFINE the window pipeline (no training, no plots)."""
    ns = {"SETTINGS": {"seed": 5509, "lookback_hours": 168, "horizon_hours": 24}}
    exec("import json, time\nimport numpy as np\nimport pandas as pd\n"
         "from pandas.tseries.holiday import USFederalHolidayCalendar", ns)
    df = pd.read_csv(DATA, parse_dates=["hour_utc"]).set_index("hour_utc").sort_index()
    ns["df"] = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    exec(cell_with("def calendar_features"), ns)                               # Part 3
    exec(cell_with("train_years = df.loc").replace("table.head()", ""), ns)
    exec(cell_with("def split_window(block"), ns)
    exec(cell_with("def make_window").split("# ---- The check ----")[0], ns)
    ns["part3_calendar_features"], ns["part3_make_window"] = ns["calendar_features"], ns["make_window"]
    part10 = cell_with("# Part 10.10")                                          # Part 10.10 (redefines them)
    ns["part10_source"] = part10
    exec(part10.split("# ---- Checks ----")[0], ns)
    ns["table_v2"] = ns["build_table"](ns["COLUMNS_V2"])
    return ns


def cloud_module():
    """Import the cloud main.py (stubs Google Cloud only if the package isn't installed; make_window doesn't use it)."""
    try:
        import google.cloud.storage  # noqa: F401
    except ImportError:
        for name in ["google", "google.cloud", "google.cloud.storage"]:
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["google.cloud"].storage = sys.modules["google.cloud.storage"]
    try:
        import keras  # noqa: F401
    except ImportError:
        sys.modules.setdefault("keras", types.ModuleType("keras"))
    sys.path.insert(0, str(CLOUD_DIR))
    import main as cloud
    return cloud


def check_card(name, card, table, split, nb_make_window, cloud, load, weather, rng):
    lookback, horizon = card["lookback_hours"], card["horizon_hours"]
    for year, block in [("2025", table.loc["2025-01-01":"2025-12-31"]), ("2026", table.loc["2026-01-01":])]:
        X, _, issue_hours = split(block, lookback, horizon)
        worst = 0.0
        for k in rng.choice(len(X), N_HOURS, replace=False):
            w_cloud = cloud.make_window(issue_hours[k], load, weather, card)
            w_nb = nb_make_window(issue_hours[k], load, weather, card)
            assert w_cloud.shape == (lookback + horizon, len(card["columns"])), w_cloud.shape
            assert np.array_equal(w_cloud, w_nb), f"{name}: cloud != notebook make_window at {issue_hours[k]}"
            assert np.allclose(w_cloud, X[k], atol=1e-5), f"{name}: cloud make_window != training window at {issue_hours[k]}"
            worst = max(worst, float(np.abs(w_cloud - X[k]).max()))
        print(f"{name}, {year}: {N_HOURS} random issue hours | cloud == notebook make_window (exact) "
              f"== training windows (max diff {worst:.1e})")


def main():
    nb = notebook_namespace()
    cloud = cloud_module()
    rng = np.random.default_rng(5509)
    df = nb["df"]
    load, weather = df["load_mw"], df[nb["WEATHER"]]

    # 1. same code
    main_py = (CLOUD_DIR / "main.py").read_text()
    assert shared_block(main_py) == shared_block(nb["part10_source"]), "the shared block differs: notebook vs cloud"
    print(f"shared feature block: identical text in the notebook and the cloud ({shared_block(main_py).count(chr(10))} lines)")

    # 2. old card: the live model's inputs are unchanged
    old_cal = nb["part3_calendar_features"](df.index)
    new_cal = cloud.calendar_features(df.index)[old_cal.columns]
    assert old_cal.equals(new_cal), "the original 8 calendar columns changed"
    print(f"original 8 calendar columns: identical for all {len(df):,} hours 2023-2026")
    old_card = nb["card"]
    assert old_card["columns"] == nb["COLUMNS"]
    check_card("OLD card (14 columns)", old_card, nb["table"], nb["split_window"], nb["part3_make_window"],
               cloud, load, weather, rng)

    # 3. new card: 18 columns
    new_card = dict(old_card, columns=nb["COLUMNS_V2"])
    check_card("NEW card (18 columns)", new_card, nb["table_v2"], nb["split_window_v2"], nb["make_window"],
               cloud, load, weather, rng)

    # 4. the range: hazen quantiles of 3 sorted values == sort
    for _ in range(50):
        one_forecast = rng.normal(size=(1, 24, 3))
        piles = cloud.predict_piles({"load_std": 1.0, "load_mean": 0.0}, one_forecast, medians_only=False)
        lo_c, mid_c, hi_c = cloud.low_expected_high(piles)
        srt = np.sort(one_forecast[0], axis=-1)
        assert np.allclose(lo_c, srt[:, 0]) and np.allclose(mid_c, srt[:, 1]) and np.allclose(hi_c, srt[:, 2])
    print("cloud low/expected/high (hazen quantiles of 3 sorted values) == notebook np.sort")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
