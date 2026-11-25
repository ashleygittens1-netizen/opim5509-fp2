"""Run the WHOLE cloud function (run_once) locally against a fake bucket, for an old-style model (14 columns, like the
live model) and a new-style model (18 columns, a 3-member Average ensemble like Part 10.11).

Run from the project folder (needs tensorflow + google-cloud-storage in .venv; nothing touches Google Cloud):
    .venv/bin/python opim5509-fp2/tests/test_cloud_run_once.py

For each: status "ok", range_method lstm_quantiles, 24 rows, no filled hours, and the cloud's low/expected/high equal
what the notebook would forecast for the same issue hour (Part 3/10.10 window -> model.predict -> sort -> widen).
The models are small and untrained: this tests the plumbing, not the accuracy.
"""
import io
import json
import os
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_make_window import cloud_module, notebook_namespace   # noqa: E402

import keras  # noqa: E402

NOW = datetime(2026, 10, 10, 14, 20, tzinfo=timezone.utc)   # inside the class data (it ends 2026-10-16)


class FakeBlob:
    def __init__(self, store, key):
        self.store, self.key = store, key

    def exists(self):
        return self.key in self.store

    def download_as_bytes(self):
        return self.store[self.key]

    def download_as_text(self):
        return self.store[self.key].decode()

    def download_to_filename(self, path):
        Path(path).write_bytes(self.store[self.key])

    def upload_from_string(self, data, content_type=None):
        self.store[self.key] = data.encode() if isinstance(data, str) else data


class FakeBucket:
    def __init__(self, store):
        self.store = store

    def blob(self, key):
        return FakeBlob(self.store, key)


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def gru(n_cols, name, compile_model=True):
    model = keras.Sequential(name=name)
    model.add(keras.layers.Input(shape=(192, n_cols)))
    model.add(keras.layers.GRU(16))
    model.add(keras.layers.Dense(72))
    model.add(keras.layers.Reshape((24, 3)))
    if compile_model:                       # like a trained single model: remembers a loss the cloud doesn't have
        def pinball_loss_per_sample(y_true, y_pred):
            return keras.ops.mean(y_pred, axis=(1, 2))
        model.compile(optimizer="adam", loss=pinball_loss_per_sample)
    return model


def bucket_files(nb, model, card):
    df = nb["df"]
    this_hour = pd.Timestamp(NOW).floor("h")
    past = df.loc[:this_hour - pd.Timedelta(hours=1)]
    load_csv = pd.DataFrame({"hour_utc": past.index.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                             "load_mw_5min_avg": past["load_mw"].values}).to_csv(index=False)
    future = df.loc[this_hour:this_hour + pd.Timedelta(hours=48), nb["WEATHER"]]      # a "perfect" forecast
    weather_csv = future.assign(scraped_hour_utc=(this_hour - pd.Timedelta(hours=1)).isoformat(),
                                target_hour_utc=future.index.map(lambda t: t.isoformat())).to_csv(index=False)
    with tempfile.TemporaryDirectory() as folder:
        model.save(os.path.join(folder, "m.keras"))
        model_bytes = Path(folder, "m.keras").read_bytes()
    return {"energy/models/model.keras": model_bytes, "energy/models/model_card.json": json.dumps(card).encode(),
            "energy/datasets/ct_load_5min_hourly_master.csv": load_csv.encode(),
            "energy/datasets/bdl_weather_forecast_master.csv": weather_csv.encode()}


def run(cloud, nb, label, model, card, nb_make_window):
    store = bucket_files(nb, model, card)
    cloud.storage = types.SimpleNamespace(Client=lambda project=None: types.SimpleNamespace(bucket=lambda name: FakeBucket(store)))
    cloud.datetime = FixedDatetime
    summary = cloud.run_once(dry_run=False)
    assert summary["status"] == "ok", summary
    latest = pd.read_csv(io.BytesIO(store["energy/forecasts/latest.csv"]))
    assert len(latest) == 24 and set(latest["range_method"]) == {"lstm_quantiles"}
    assert summary["filled_load_values"] == 0 and summary["filled_weather_values"] == 0, summary

    # what the notebook would forecast for the same issue hour
    issue = pd.Timestamp(NOW).floor("h")
    window = nb_make_window(issue, nb["df"]["load_mw"], nb["df"][nb["WEATHER"]], card)
    mw = model.predict(window[np.newaxis], verbose=0)[0] * card["load_std"] + card["load_mean"]
    low, mid, high = np.sort(mw, axis=-1).T
    low, high = mid - card["range_widen"] * (mid - low), mid + card["range_widen"] * (high - mid)
    gap = max(np.abs(latest["predicted_low_mw"] - low).max(), np.abs(latest["predicted_load_mw"] - mid).max(),
              np.abs(latest["predicted_high_mw"] - high).max())
    assert gap <= 0.06, f"{label}: cloud forecast differs from the notebook's by {gap:.3f} MW"
    run_summary = json.loads(store["energy/forecasts/run_summary.json"])
    print(f"{label}: status ok | {len(latest)} rows, {latest['target_hour_utc'].iloc[0]} .. {latest['target_hour_utc'].iloc[-1]} "
          f"| range_method lstm_quantiles | cloud == notebook forecast (max diff {gap:.3f} MW, rounding) "
          f"| network: {run_summary['network'] if 'network' in run_summary else ', '.join(run_summary['layers'])}")


def main():
    nb = notebook_namespace()
    cloud = cloud_module()
    base = {k: v for k, v in nb["card"].items()}
    base.update(range_method="lstm_quantiles", quantiles=[0.1, 0.5, 0.9], range_widen=1.65, weather="nws",
                trained_at="test")
    keras.utils.set_random_seed(1)

    old_card = dict(base, columns=nb["COLUMNS"])
    run(cloud, nb, "OLD-style model (14 columns, like the live one)", gru(14, "old"), old_card, nb["part3_make_window"])

    new_card = dict(base, columns=nb["COLUMNS_V2"], range_widen=1.55)
    members = [gru(18, f"member_{k}", compile_model=False) for k in range(1, 4)]
    window_in = keras.Input(shape=(192, 18), name="window")
    ensemble = keras.Model(window_in, keras.layers.Average(name="average")([m(window_in) for m in members]))
    run(cloud, nb, "NEW-style model (18 columns, 3-member Average ensemble)", ensemble, new_card, nb["make_window"])
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
