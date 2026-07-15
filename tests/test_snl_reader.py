from pathlib import Path
import pandas as pd
from battery_bench.readers import SNLReader


def test_snl_reader_with_synthetic_pair(tmp_path: Path):
    cell = "SNL_demo_LFP_25C"
    pd.DataFrame({
        "Cycle_Index": [1, 1, 2, 2],
        "Voltage (V)": [3.3, 3.2, 3.3, 3.1],
        "Current (A)": [1.0, 1.0, 1.0, 1.0],
        "Cell_Temperature (C)": [25, 25, 25, 25],
        "Discharge_Capacity (Ah)": [0.0, 1.0, 0.0, 0.95],
        "Charge_Capacity (Ah)": [0.0, 1.0, 0.0, 0.96],
        "Test_Time (s)": [0, 1, 2, 3],
    }).to_csv(tmp_path / f"{cell}_timeseries.csv", index=False)
    pd.DataFrame({
        "Cycle_Index": [1, 2, 3, 4, 5, 6],
        "Discharge_Capacity (Ah)": [1.0, 0.98, 0.96, 0.94, 0.92, 0.78],
        "Charge_Capacity (Ah)": [1.01, 0.99, 0.97, 0.95, 0.93, 0.79],
        "Cell_Temperature (C)": [25] * 6,
    }).to_csv(tmp_path / f"{cell}_cycle_data.csv", index=False)
    bundle = SNLReader(tmp_path, reference_cycles=3).read()
    assert len(bundle.timeseries) == 4
    assert len(bundle.cycles) == 6
    assert bundle.cycles["soh_capacity"].notna().all()
    assert bundle.cycles["rul_cycles"].notna().any()
