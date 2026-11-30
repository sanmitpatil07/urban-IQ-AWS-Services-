"""
Unit and integration tests for Amazon SageMaker AI ML integration.

Tests verify:
1. SageMaker-compatible training entry point execution on CPU.
2. Preservation of model architectures (HGBR, RF).
3. Enforcement of cost control rules (rejection of GPU instances).
4. Reading training datasets from S3 / local channels.
5. Saving model artifacts and metadata in SageMaker layout.
6. Model evaluation using existing metrics (RMSE, R², physics consistency).
7. Preservation of existing local inference functionality.
8. Model version metadata schema completeness.
"""

import json
import os
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

from urban_heat.sagemaker_integration import (
    SageMakerTrainingConfig,
    build_model_version_metadata,
    package_and_upload_model_artifacts,
    prepare_training_dataset_s3,
    verify_local_inference,
    DEFAULT_SAGEMAKER_CPU_INSTANCE,
    DEFAULT_MODEL_VERSION,
)
from urban_heat.sagemaker_train import (
    evaluate_physics_and_data_loss,
    load_dataset,
    train_sagemaker_model,
)
from urban_heat.storage import LocalStorageAdapter


class TestSageMakerCostControls:
    """Verifies that cost controls strictly reject GPU instances and require CPU."""

    def test_default_instance_is_cpu(self):
        """Ensure default instance type is lightweight CPU (ml.m5.large)."""
        cfg = SageMakerTrainingConfig(city="pune")
        assert cfg.instance_type == DEFAULT_SAGEMAKER_CPU_INSTANCE
        assert "m5" in cfg.instance_type

    def test_gpu_instance_types_prohibited(self):
        """Ensure GPU instance types (p3, g4, g5, inf) are strictly rejected with ValueError."""
        with pytest.raises(ValueError, match="GPU instance type 'ml.g4dn.xlarge' is prohibited"):
            SageMakerTrainingConfig(instance_type="ml.g4dn.xlarge")

        with pytest.raises(ValueError, match="GPU instance type 'ml.p3.2xlarge' is prohibited"):
            SageMakerTrainingConfig(instance_type="ml.p3.2xlarge")


class TestModelVersionMetadata:
    """Verifies the model version metadata schema."""

    def test_metadata_schema_completeness(self):
        """Ensure metadata includes model version, feature schemas, metrics, and timestamps."""
        metrics = {
            "rmse": 1.15,
            "r2": 0.58,
            "physics_consistency_score_pct": 100.0,
            "ndvi_monotonicity_violation_pct": 0.0,
            "ndbi_monotonicity_violation_pct": 0.0,
        }
        meta = build_model_version_metadata(
            city="pune",
            model_type="hgbr",
            feature_names=["ndvi", "ndbi", "dist_center_km"],
            evaluation_metrics=metrics,
            version="2.4.0",
            s3_artifact_uri="s3://urban-iq-satellite-data/urban-iq/pune/models/hgbr/v2.4.0/model.tar.gz",
        )

        assert meta["model_version"] == "2.4.0"
        assert meta["city"] == "pune"
        assert meta["model_type"] == "hgbr"
        assert meta["evaluation_metrics"]["rmse"] == 1.15
        assert meta["evaluation_metrics"]["physics_consistency_score_pct"] == 100.0
        assert meta["runtime_environment"]["compute_device"] == "cpu"
        assert meta["runtime_environment"]["sagemaker_compatible"] is True
        assert len(meta["input_schema"]["features"]) == 3


class TestDatasetLoadingAndPreparation:
    """Verifies training dataset loading from local or S3 input channels."""

    def test_load_dataset_geojson(self):
        """Verify load_dataset extracts features and computes center distance."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            n = 20
            gdf = gpd.GeoDataFrame({
                "lst": np.random.uniform(30.0, 40.0, n),
                "ndvi": np.random.uniform(0.1, 0.5, n),
                "ndbi": np.random.uniform(0.0, 0.4, n),
                "geometry": [Point(73.85 + i * 0.01, 18.52 + i * 0.01) for i in range(n)],
            })
            geojson_path = tmp / "pune_zones.geojson"
            gdf.to_file(geojson_path, driver="GeoJSON")

            df, cx, cy = load_dataset(str(geojson_path), city="pune")
            assert len(df) == 20
            assert "dist_center_km" in df.columns
            assert abs(cx - 73.85) < 1.0
            assert abs(cy - 18.52) < 1.0


class TestSageMakerTrainingAndArtifacts:
    """Verifies training execution and model.tar.gz artifact creation."""

    def test_train_sagemaker_hgbr_cpu(self):
        """Verify training HGBR on CPU inside SageMaker directory structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_dir = root / "train"
            train_dir.mkdir()
            model_dir = root / "model"
            model_dir.mkdir()
            output_dir = root / "output"
            output_dir.mkdir()

            # Create test GeoJSON dataset
            n = 30
            gdf = gpd.GeoDataFrame({
                "lst": np.linspace(38.0, 30.0, n),
                "ndvi": np.linspace(0.1, 0.6, n),
                "ndbi": np.linspace(0.5, 0.1, n),
                "geometry": [Point(73.85 + i * 0.005, 18.52 + i * 0.005) for i in range(n)],
            })
            gdf.to_file(train_dir / "pune_zones.geojson", driver="GeoJSON")

            # Run training
            metadata = train_sagemaker_model(
                model_type="hgbr",
                feature_mode="relative_spatial",
                city="pune",
                data_dir=str(train_dir),
                model_dir=str(model_dir),
                output_dir=str(output_dir),
                device="cpu",
            )

            assert (model_dir / "model.joblib").exists()
            assert (model_dir / "model_metadata.json").exists()
            assert (output_dir / "evaluation.json").exists()

            metrics = metadata["evaluation_metrics"]
            assert "rmse" in metrics
            assert "r2" in metrics
            assert metrics["physics_consistency_score_pct"] >= 95.0

            # Package and upload artifacts
            pkg = package_and_upload_model_artifacts(
                model_dir=model_dir,
                city="pune",
                model_type="hgbr",
            )
            assert pkg["archive_size_bytes"] > 0

            # Verify local inference with the trained artifact
            inf = verify_local_inference(model_dir)
            assert inf["status"] == "VERIFIED"
            assert inf["physics_monotonic_cooling"] is True

    def test_train_sagemaker_rf_cpu(self):
        """Verify training Random Forest baseline on CPU."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_dir = root / "train"
            train_dir.mkdir()
            model_dir = root / "model"
            model_dir.mkdir()
            output_dir = root / "output"
            output_dir.mkdir()

            n = 25
            gdf = gpd.GeoDataFrame({
                "lst": np.linspace(37.0, 32.0, n),
                "ndvi": np.linspace(0.1, 0.4, n),
                "ndbi": np.linspace(0.4, 0.1, n),
                "geometry": [Point(73.85 + i * 0.005, 18.52 + i * 0.005) for i in range(n)],
            })
            gdf.to_file(train_dir / "pune_zones.geojson", driver="GeoJSON")

            metadata = train_sagemaker_model(
                model_type="rf",
                city="pune",
                data_dir=str(train_dir),
                model_dir=str(model_dir),
                output_dir=str(output_dir),
                device="cpu",
            )

            assert (model_dir / "model.joblib").exists()
            assert metadata["model_type"] == "rf"
            assert "rmse" in metadata["evaluation_metrics"]
