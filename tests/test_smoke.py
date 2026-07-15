from pathlib import Path
import pandas as pd
from battery_bench.readers import Stanford49Reader
from battery_bench.datasets import WindowConfig, make_soc_feature_table
from battery_bench.models.physics import CoulombCounter

ROOT = Path(__file__).resolve().parents[1]

def test_stanford_reader_schema():
    bundle = Stanford49Reader(ROOT / "data/interim/stanford49").read(sample_rows=500)
    assert not bundle.timeseries.empty
    assert {"time_s", "voltage_v", "current_a", "soc"}.issubset(bundle.timeseries.columns)


def test_window_features():
    bundle = Stanford49Reader(ROOT / "data/interim/stanford49").read(sample_rows=500)
    frame = bundle.timeseries[bundle.timeseries["profile_id"].notna()]
    features = make_soc_feature_table(frame, WindowConfig(window_length=60, stride=30))
    assert not features.empty


def test_coulomb_counter():
    counter = CoulombCounter(50.0)
    soc = counter.run([0, 1, 2], [10, 10, 10], 0.8)
    assert soc[-1] < soc[0]
