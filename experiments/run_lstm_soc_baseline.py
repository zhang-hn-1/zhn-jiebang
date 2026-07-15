from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from time import perf_counter
import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    raise ImportError("Install PyTorch first: pip install -r requirements-dl.txt") from exc

from battery_bench.datasets import WindowConfig, SequenceWindowDataset
from battery_bench.evaluation import regression_metrics
from battery_bench.models.dl import LSTMSOCRegressor
from battery_bench.registry import append_result, new_run_id


def to_arrays(dataset: SequenceWindowDataset, split: str):
    indices = [i for i, meta in enumerate(dataset.meta) if meta["split"] == split]
    if not indices:
        raise ValueError(f"No windows found for split={split}")
    x = np.stack([dataset.x[i] for i in indices]).astype(np.float32)
    y = np.asarray([dataset.y[i] for i in indices], dtype=np.float32)
    meta = [dataset.meta[i] for i in indices]
    return torch.from_numpy(x), torch.from_numpy(y), meta


def main() -> None:
    parser = argparse.ArgumentParser(description="LSTM SOC baseline on Stanford49")
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--owner", default="Dr.Zhang")
    args = parser.parse_args()
    root = Path(args.project_root)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    frame = pd.read_csv(root / "data/processed/stanford49/timeseries.csv.gz")
    frame = frame[frame["profile_id"].notna()].copy()
    dataset = SequenceWindowDataset(frame, WindowConfig(args.window, args.stride))
    x_train, y_train, _ = to_arrays(dataset, "train")
    x_val, y_val, _ = to_arrays(dataset, "validation")
    x_test, y_test, meta_test = to_arrays(dataset, "test")

    mean = x_train.mean(dim=(0, 1), keepdim=True)
    std = x_train.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
    train_loader = DataLoader(
        TensorDataset((x_train - mean) / std, y_train),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = LSTMSOCRegressor(input_size=x_train.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    start = perf_counter()
    best_state = None
    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_pred = model((x_val - mean) / std)
            val_rmse = float(torch.sqrt(loss_fn(val_pred, y_val)))
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_rmse": val_rmse})
        print(f"epoch={epoch} val_rmse={val_rmse:.6f}")
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    runtime = perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    infer_start = perf_counter()
    with torch.no_grad():
        test_pred = model((x_test - mean) / std).cpu().numpy()
    inference_ms = (perf_counter() - infer_start) * 1000.0 / len(test_pred)
    metrics = regression_metrics(y_test.numpy(), test_pred)

    run_id = new_run_id("SOC_ST49_LSTM")
    run_dir = root / "results/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    prediction = pd.DataFrame(meta_test)
    prediction["soc"] = y_test.numpy()
    prediction["prediction"] = test_pred
    prediction["error"] = prediction["prediction"] - prediction["soc"]
    prediction_path = run_dir / "predictions.csv"
    checkpoint_path = run_dir / "model.pt"
    prediction.to_csv(prediction_path, index=False)
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_mean": mean,
        "feature_std": std,
        "window": args.window,
        "features": ["voltage_v", "current_a"],
    }, checkpoint_path)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    append_result(root / "results/results_registry.csv", {
        "run_id": run_id,
        "dataset_id": "stanford49_lfp_49ah",
        "dataset_version": "prepared_1hz_v1",
        "task": "soc",
        "method_family": "deep_learning",
        "model_name": "LSTM",
        "input_features": ["voltage_v", "current_a"],
        "target": "soc",
        "window_length": args.window,
        "split_name": "fixed_profile_split",
        "train_partition": "profiles_1_5",
        "validation_partition": "profile_6",
        "test_partition": "profile_7",
        "random_seed": args.seed,
        **metrics,
        "training_runtime_s": runtime,
        "inference_runtime_ms": inference_ms,
        "owner": args.owner,
        "checkpoint_path": str(checkpoint_path.relative_to(root)),
        "prediction_path": str(prediction_path.relative_to(root)),
        "status": "completed",
    })
    print(run_id, metrics)


if __name__ == "__main__":
    main()
