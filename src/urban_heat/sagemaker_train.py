"""
Amazon SageMaker AI Training Entry Point for Urban-IQ.

Supports:
- Physics-Informed Neural Network (PINN) with thermodynamic monotonicity loss.
- HistGradientBoostingRegressor (HGBR) with native monotonic constraints.
- Random Forest (RF) baseline.

Adheres to SageMaker container conventions:
- Training data read from SM_CHANNEL_TRAIN (or --train / --data-dir CLI argument).
- Model artifacts saved to SM_MODEL_DIR (or --model-dir CLI argument).
- Output evaluation & metrics saved to SM_OUTPUT_DATA_DIR (or --output-data-dir).
- Standard CPU execution compatible with 'ml.m5.large' or local Docker mode.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

# Force UTF-8 on Windows
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("urban_heat.sagemaker_train")

# Add src to python path if not present
current_dir = Path(__file__).resolve().parent
if (current_dir.parent / "src").exists():
    sys.path.insert(0, str(current_dir.parent / "src"))
elif (current_dir / "src").exists():
    sys.path.insert(0, str(current_dir / "src"))

try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except Exception:
    gpd = None
    GEOPANDAS_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from urban_heat.model import PhysicsInformedMLP, train_physics_informed_mlp
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    optim = None
    PhysicsInformedMLP = None
    train_physics_informed_mlp = None
    TORCH_AVAILABLE = False

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


MODEL_VERSION = "2.4.0"


def parse_args():
    """Parse SageMaker environment variables and CLI parameters."""
    parser = argparse.ArgumentParser(description="Urban-IQ SageMaker Training Entry Point")

    # SageMaker default container paths
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
        help="Directory where model artifacts will be saved for packaging.",
    )
    parser.add_argument(
        "--output-data-dir",
        type=str,
        default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"),
        help="Directory where evaluation metrics and audit logs will be written.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"),
        help="Directory or file path containing training dataset.",
    )

    # Model configuration
    parser.add_argument(
        "--city",
        type=str,
        default="pune",
        help="City municipality name (e.g. pune, mumbai, delhi).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["pinn", "hgbr", "rf"],
        default="hgbr",
        help="Model architecture: 'pinn' (Physics-Informed MLP), 'hgbr' (Monotonic Gradient Boosting), 'rf' (Random Forest).",
    )
    parser.add_argument(
        "--feature-mode",
        type=str,
        choices=["relative_spatial", "pure_biophysical"],
        default="relative_spatial",
        help="Feature schema: 'relative_spatial' (ndvi, ndbi, dist_center_km) or 'pure_biophysical' (ndvi, ndbi).",
    )

    # PINN hyperparameters
    parser.add_argument("--epochs", type=int, default=150, help="Max training epochs for PINN.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size for PINN training.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW optimizer.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularization.")
    parser.add_argument("--lambda-phys", type=float, default=1.5, help="Thermodynamic monotonicity penalty weight.")
    parser.add_argument("--hidden-dims", type=str, default="64,64,32", help="Comma-separated hidden layer dimensions.")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device: 'cpu' strictly enforced.")

    return parser.parse_args()


def load_dataset(data_path: str, city: str = "pune") -> Tuple[pd.DataFrame, float, float]:
    """
    Loads dataset from a directory, GeoJSON, CSV, or Parquet file.
    Returns DataFrame and municipal center coordinates (center_x, center_y).
    """
    path = Path(data_path)
    center_x, center_y = 73.8567, 18.5204

    if path.is_dir():
        # Look for candidate files in directory
        candidates = list(path.glob(f"*{city}*zones.geojson")) + list(path.glob("*.geojson")) + list(path.glob("*.csv")) + list(path.glob("*.parquet"))
        if not candidates:
            # Check for fallback data in local data/ directory if testing locally
            local_fallback = Path(f"data/{city}/processed/{city}_zones.geojson")
            if local_fallback.exists():
                path = local_fallback
            else:
                raise FileNotFoundError(f"No suitable dataset found in {data_path} or {local_fallback}")
        else:
            path = candidates[0]

    logger.info("Loading training dataset from %s", path)

    if path.suffix.lower() == ".geojson":
        if not GEOPANDAS_AVAILABLE:
            raise ImportError("geopandas is required to load GeoJSON datasets.")
        gdf = gpd.read_file(path)
        df = gdf.dropna(subset=["lst", "ndvi", "ndbi"]).copy()
        
        # Calculate centroids and distance to center
        if "centroid_x" in df.columns and "centroid_y" in df.columns:
            cx, cy = df["centroid_x"], df["centroid_y"]
        else:
            try:
                proj = df.to_crs(epsg=3857).geometry.centroid.to_crs(epsg=4326)
                cx, cy = proj.x, proj.y
            except Exception:
                cx = pd.Series([73.85] * len(df), index=df.index)
                cy = pd.Series([18.52] * len(df), index=df.index)

        center_x = float(cx.mean())
        center_y = float(cy.mean())

        d_lon = (cx - center_x) * 105.4
        d_lat = (cy - center_y) * 110.7
        df["dist_center_km"] = np.sqrt(d_lon**2 + d_lat**2)
        return df, center_x, center_y

    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in [".parquet", ".pq"]:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported dataset extension '{path.suffix}'. Supported: .geojson, .csv, .parquet")

    df = df.dropna(subset=["lst", "ndvi", "ndbi"]).copy()
    if "dist_center_km" not in df.columns:
        df["dist_center_km"] = 1.0

    return df, center_x, center_y


def evaluate_physics_and_data_loss(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    model_type: str,
) -> Dict[str, Any]:
    """
    Evaluates both data prediction error (RMSE, R²) and
    thermodynamic monotonicity compliance:
    1. d(LST)/d(NDVI) <= 0: Vegetative cooling consistency
    2. d(LST)/d(NDBI) >= 0: Built-up heating consistency
    """
    y_pred = model.predict(X_test)
    if TORCH_AVAILABLE and torch is not None and isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy().flatten()
    else:
        y_pred = np.asarray(y_pred).flatten()

    y_test_flat = np.asarray(y_test).flatten()

    rmse = float(np.sqrt(mean_squared_error(y_test_flat, y_pred)))
    r2 = float(r2_score(y_test_flat, y_pred))

    # Test perturbation: Delta NDVI >= 0 (+0.15) must result in non-positive LST delta
    X_ndvi_up = X_test.copy()
    X_ndvi_up[:, 0] = np.clip(X_ndvi_up[:, 0] + 0.15, -1.0, 1.0)
    pred_ndvi_up = model.predict(X_ndvi_up)
    if TORCH_AVAILABLE and torch is not None and isinstance(pred_ndvi_up, torch.Tensor):
        pred_ndvi_up = pred_ndvi_up.detach().cpu().numpy().flatten()
    else:
        pred_ndvi_up = np.asarray(pred_ndvi_up).flatten()

    ndvi_violations = np.maximum(0.0, pred_ndvi_up - y_pred)
    ndvi_violation_rate = float((ndvi_violations > 1e-4).mean() * 100.0)

    # Test perturbation: Delta NDBI >= 0 (+0.15) must result in non-negative LST delta
    X_ndbi_up = X_test.copy()
    X_ndbi_up[:, 1] = np.clip(X_ndbi_up[:, 1] + 0.15, -1.0, 1.0)
    pred_ndbi_up = model.predict(X_ndbi_up)
    if TORCH_AVAILABLE and torch is not None and isinstance(pred_ndbi_up, torch.Tensor):
        pred_ndbi_up = pred_ndbi_up.detach().cpu().numpy().flatten()
    else:
        pred_ndbi_up = np.asarray(pred_ndbi_up).flatten()

    ndbi_violations = np.maximum(0.0, y_pred - pred_ndbi_up)
    ndbi_violation_rate = float((ndbi_violations > 1e-4).mean() * 100.0)

    physics_loss_term = float(np.mean(ndvi_violations**2 + ndbi_violations**2))
    physics_consistency_score = round(100.0 - ((ndvi_violation_rate + ndbi_violation_rate) / 2.0), 2)

    return {
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "physics_loss_term": round(physics_loss_term, 6),
        "physics_consistency_score_pct": physics_consistency_score,
        "ndvi_monotonicity_violation_pct": round(ndvi_violation_rate, 2),
        "ndbi_monotonicity_violation_pct": round(ndbi_violation_rate, 2),
    }


def train_sagemaker_model(
    model_type: str = "hgbr",
    feature_mode: str = "relative_spatial",
    city: str = "pune",
    data_dir: str = "/opt/ml/input/data/train",
    model_dir: str = "/opt/ml/model",
    output_dir: str = "/opt/ml/output/data",
    epochs: int = 150,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_phys: float = 1.5,
    hidden_dims: List[int] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Executes training workflow and saves artifacts according to SageMaker spec.
    """
    if hidden_dims is None:
        hidden_dims = [64, 64, 32]

    # Strictly enforce CPU execution
    device = "cpu"
    logger.info("Initializing Urban-IQ model training (%s, %s, CPU)", model_type.upper(), feature_mode)

    df, center_x, center_y = load_dataset(data_dir, city=city)
    feature_names = ["ndvi", "ndbi"] if feature_mode == "pure_biophysical" else ["ndvi", "ndbi", "dist_center_km"]

    X = df[feature_names].values.astype(np.float32)
    y = df["lst"].values.astype(np.float32)

    logger.info("Dataset loaded: %d samples, features: %s", len(X), feature_names)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_dir_path = Path(model_dir)
    model_dir_path.mkdir(parents=True, exist_ok=True)
    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    timestamp_iso = datetime.now(timezone.utc).isoformat()

    if model_type == "pinn":
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for PINN training.")

        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=42)
        pinn_model, history = train_physics_informed_mlp(
            X_tr,
            y_tr,
            X_val,
            y_val,
            hidden_dims=hidden_dims,
            lr=lr,
            weight_decay=weight_decay,
            lambda_phys=lambda_phys,
            epochs=epochs,
            batch_size=batch_size,
            patience=20,
            device="cpu",
        )

        metrics = evaluate_physics_and_data_loss(pinn_model, X_test, y_test, feature_names, "pinn")
        metrics["pinn_epochs_trained"] = len(history.get("train_loss", []))
        metrics["final_train_loss"] = round(float(history["train_loss"][-1]), 4)
        metrics["final_physics_loss"] = round(float(history["physics_loss"][-1]), 4)

        # Save PyTorch checkpoint
        checkpoint_path = model_dir_path / "model.pt"
        torch.save(
            {
                "state_dict": pinn_model.state_dict(),
                "hidden_dims": hidden_dims,
                "input_dim": len(feature_names),
                "feature_names": feature_names,
                "center_x": center_x,
                "center_y": center_y,
                "X_mean": pinn_model.X_mean.cpu(),
                "X_std": pinn_model.X_std.cpu(),
                "y_mean": pinn_model.y_mean.cpu(),
                "y_std": pinn_model.y_std.cpu(),
                "model_version": MODEL_VERSION,
            },
            checkpoint_path,
        )
        artifact_name = "model.pt"

    elif model_type == "rf":
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_split=4,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        metrics = evaluate_physics_and_data_loss(rf, X_test, y_test, feature_names, "rf")
        model_artifact_path = model_dir_path / "model.joblib"
        joblib.dump(rf, model_artifact_path)
        artifact_name = "model.joblib"

    else:
        # Default: HistGradientBoosting with thermodynamic monotonic constraints
        monotonic_cst = [-1, 1] if feature_mode == "pure_biophysical" else [-1, 1, 0]
        hgbr = HistGradientBoostingRegressor(
            monotonic_cst=monotonic_cst,
            max_iter=250,
            max_depth=12,
            learning_rate=0.05,
            min_samples_leaf=8,
            l2_regularization=0.1,
            random_state=42,
        )
        hgbr.fit(X_train, y_train)
        metrics = evaluate_physics_and_data_loss(hgbr, X_test, y_test, feature_names, "hgbr")
        model_artifact_path = model_dir_path / "model.joblib"
        joblib.dump(hgbr, model_artifact_path)
        artifact_name = "model.joblib"

    # Version Metadata
    metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_type": model_type,
        "feature_mode": feature_mode,
        "feature_names": feature_names,
        "input_schema": {
            "features": [
                {"name": "ndvi", "type": "float32", "range": "[-1.0, 1.0]", "constraint": "monotonic_decreasing"},
                {"name": "ndbi", "type": "float32", "range": "[-1.0, 1.0]", "constraint": "monotonic_increasing"},
            ] + ([{"name": "dist_center_km", "type": "float32", "range": "[0.0, inf)", "constraint": "unconstrained"}] if feature_mode != "pure_biophysical" else []),
            "target": {"name": "lst", "type": "float32", "unit": "celsius"},
        },
        "training_city": city.lower(),
        "center_coordinates": {"lat": center_y, "lon": center_x},
        "evaluation_metrics": metrics,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "artifact_name": artifact_name,
        "trained_at_utc": timestamp_iso,
        "compute_environment": {
            "device": "cpu",
            "framework": "pytorch" if model_type == "pinn" else "scikit-learn",
            "sagemaker_compatible": True,
        },
    }

    metadata_path = model_dir_path / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save duplicate metrics in output_data_dir for SageMaker metrics parsing
    metrics_path = out_dir_path / "evaluation.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Training complete. Artifact saved to %s/%s", model_dir, artifact_name)
    logger.info("Evaluation: RMSE=%.3f°C, R²=%.4f, PhysicsConsistency=%.1f%%", metrics["rmse"], metrics["r2"], metrics["physics_consistency_score_pct"])

    return metadata


def main():
    args = parse_args()
    hidden_dims = [int(h.strip()) for h in args.hidden_dims.split(",") if h.strip()]

    train_sagemaker_model(
        model_type=args.model_type,
        feature_mode=args.feature_mode,
        city=args.city,
        data_dir=args.train,
        model_dir=args.model_dir,
        output_dir=args.output_data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_phys=args.lambda_phys,
        hidden_dims=hidden_dims,
        device="cpu",
    )


if __name__ == "__main__":
    main()
