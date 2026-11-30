#!/usr/bin/env python3
"""
SageMaker AI Lightweight CPU Experimentation Workflow for Urban-IQ.

Demonstrates:
1. Preparing dataset from local or S3.
2. Executing SageMaker-compatible training on CPU (PINN or HGBR).
3. Evaluating RMSE, R², and thermodynamic monotonicity metrics.
4. Packaging model artifact into SageMaker model.tar.gz archive.
5. Verifying local inference without deploying paid always-on endpoints.

Strictly enforces cost controls:
- CPU only (no GPU instances).
- No real-time always-on endpoints.
- No automatic paid jobs.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

# Force UTF-8 on Windows
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from urban_heat.sagemaker_train import train_sagemaker_model
from urban_heat.sagemaker_integration import (
    SageMakerTrainingConfig,
    package_and_upload_model_artifacts,
    verify_local_inference,
    DEFAULT_SAGEMAKER_CPU_INSTANCE,
)
from urban_heat.utils import processed_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("urban_heat.sagemaker_experiment")


def run_experiment(
    city: str = "pune",
    model_type: str = "hgbr",
    feature_mode: str = "relative_spatial",
    epochs: int = 50,
):
    print("=" * 70)
    print("URBAN-IQ: SAGEMAKER AI CPU EXPERIMENTATION WORKFLOW")
    print("=" * 70)
    print(f"Target City:       {city.upper()}")
    print(f"Model Type:        {model_type.upper()}")
    print(f"Instance Class:    {DEFAULT_SAGEMAKER_CPU_INSTANCE} (CPU-Only)")
    print("Cost Controls:     GPU Instances & Always-On Endpoints PROHIBITED")
    print("-" * 70)

    # Validate local dataset
    local_geojson = processed_dir(city) / f"{city}_zones.geojson"
    if not local_geojson.exists():
        print(f"Error: Processed dataset not found at {local_geojson}")
        sys.exit(1)

    print(f"[1/4] Preparing dataset input channel from: {local_geojson}")

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        train_input_dir = tmp_path / "input" / "data" / "train"
        train_input_dir.mkdir(parents=True)
        model_output_dir = tmp_path / "model"
        model_output_dir.mkdir(parents=True)
        eval_output_dir = tmp_path / "output" / "data"
        eval_output_dir.mkdir(parents=True)

        # Stage dataset into SageMaker train channel
        import shutil
        staged_geojson = train_input_dir / f"{city}_zones.geojson"
        shutil.copy2(local_geojson, staged_geojson)

        print(f"[2/4] Executing SageMaker training entrypoint ({model_type.upper()} on CPU)...")
        metadata = train_sagemaker_model(
            model_type=model_type,
            feature_mode=feature_mode,
            city=city,
            data_dir=str(train_input_dir),
            model_dir=str(model_output_dir),
            output_dir=str(eval_output_dir),
            epochs=epochs,
            batch_size=64,
            lr=1e-3,
            device="cpu",
        )

        metrics = metadata["evaluation_metrics"]
        print("\n[3/4] Evaluation Metrics:")
        print(f"      - Data RMSE:             {metrics['rmse']:.3f}°C")
        print(f"      - Data R²:               {metrics['r2']:.4f}")
        print(f"      - Physics Consistency:   {metrics['physics_consistency_score_pct']:.1f}%")
        print(f"      - NDVI Violations:       {metrics['ndvi_monotonicity_violation_pct']:.2f}%")
        print(f"      - NDBI Violations:       {metrics['ndbi_monotonicity_violation_pct']:.2f}%")

        print("\n[4/4] Packaging model.tar.gz archive and verifying local inference...")
        pkg_result = package_and_upload_model_artifacts(
            model_dir=model_output_dir,
            city=city,
            model_type=model_type,
            version=metadata["model_version"],
        )
        print(f"      - Archive Packaged:      {pkg_result['archive_size_bytes']} bytes")
        print(f"      - Storage Destination:   {pkg_result.get('s3_uri') or pkg_result.get('local_path')}")

        # Verify offline local inference
        inf_result = verify_local_inference(model_output_dir)
        print(f"      - Inference Verification: {inf_result['status']}")
        print(f"      - Sample Predictions:    {inf_result['sample_predictions']} °C")
        print(f"      - Thermodynamic Cooling: {inf_result['physics_monotonic_cooling']}")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED SUCCESSFULLY (0$ GPU charges incurred)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Urban-IQ SageMaker CPU Experiment")
    parser.add_argument("--city", type=str, default="pune", help="City name")
    parser.add_argument("--model-type", type=str, choices=["hgbr", "pinn", "rf"], default="hgbr", help="Model type")
    parser.add_argument("--feature-mode", type=str, choices=["relative_spatial", "pure_biophysical"], default="relative_spatial")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs for PINN")
    args = parser.parse_args()

    run_experiment(
        city=args.city,
        model_type=args.model_type,
        feature_mode=args.feature_mode,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
