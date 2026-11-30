"""
SageMaker Integration and Artifact Management Module for Urban-IQ.

Provides:
- Preparation of SageMaker training datasets and S3 staging.
- Packaging and S3 upload of model artifacts with version metadata.
- Lightweight CPU-compatible SageMaker Estimator configuration.
- Local inference verification using saved artifacts.
- Cost-controlled execution constraints (enforcing CPU, no always-on endpoints).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tarfile
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from urban_heat.aws import get_aws_manager
from urban_heat.storage import get_storage_adapter, S3StorageAdapter, StorageAdapter
from urban_heat.utils import DATA_DIR, processed_dir

logger = logging.getLogger("urban_heat.sagemaker_integration")

DEFAULT_SAGEMAKER_CPU_INSTANCE = "ml.m5.large"
DEFAULT_MODEL_VERSION = "2.4.0"


@dataclass
class SageMakerTrainingConfig:
    """
    Configuration container for Amazon SageMaker AI training jobs.
    Enforces cost-controlled CPU execution constraints.
    """
    city: str = "pune"
    model_type: str = "hgbr"  # "hgbr", "pinn", "rf"
    feature_mode: str = "relative_spatial"
    instance_type: str = DEFAULT_SAGEMAKER_CPU_INSTANCE
    instance_count: int = 1
    max_run_seconds: int = 1800  # 30-minute hard cap to avoid runaway jobs
    use_spot_instances: bool = True
    max_wait_seconds: int = 3600
    epochs: int = 150
    lr: float = 1e-3
    lambda_phys: float = 1.5
    s3_bucket: Optional[str] = None
    s3_prefix: str = "urban-iq"
    role_arn: Optional[str] = None

    def __post_init__(self):
        # Strict validation: prevent GPU instances to control costs
        inst = self.instance_type.lower()
        gpu_identifiers = ["p2", "p3", "p4", "p5", "g3", "g4", "g5", "g6", "inf", "trn", "gpu"]
        if any(f"ml.{gpu}" in inst or f".{gpu}" in inst or inst.startswith(gpu) for gpu in gpu_identifiers):
            raise ValueError(
                f"GPU instance type '{self.instance_type}' is prohibited by Urban-IQ cost control policy. "
                f"Please use a standard CPU instance such as '{DEFAULT_SAGEMAKER_CPU_INSTANCE}' or 'local'."
            )

    @classmethod
    def from_env(cls, city: str = "pune", model_type: str = "hgbr") -> SageMakerTrainingConfig:
        return cls(
            city=city.lower(),
            model_type=model_type.lower(),
            instance_type=os.getenv("SAGEMAKER_INSTANCE_TYPE", DEFAULT_SAGEMAKER_CPU_INSTANCE),
            instance_count=int(os.getenv("SAGEMAKER_INSTANCE_COUNT", "1")),
            use_spot_instances=os.getenv("SAGEMAKER_USE_SPOT", "true").lower() == "true",
            s3_bucket=os.getenv("URBAN_HEAT_S3_BUCKET"),
            s3_prefix=os.getenv("URBAN_HEAT_S3_PREFIX", "urban-iq"),
            role_arn=os.getenv("SAGEMAKER_ROLE_ARN"),
        )


def build_model_version_metadata(
    city: str,
    model_type: str,
    feature_names: List[str],
    evaluation_metrics: Dict[str, Any],
    version: str = DEFAULT_MODEL_VERSION,
    s3_artifact_uri: Optional[str] = None,
    s3_dataset_uri: Optional[str] = None,
    training_job_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Constructs standardized Urban-IQ model version metadata."""
    return {
        "model_version": version,
        "city": city.lower(),
        "model_type": model_type.lower(),
        "feature_names": feature_names,
        "input_schema": {
            "features": [
                {"name": "ndvi", "type": "float32", "range": "[-1.0, 1.0]", "physics_constraint": "dLST/dNDVI <= 0"},
                {"name": "ndbi", "type": "float32", "range": "[-1.0, 1.0]", "physics_constraint": "dLST/dNDBI >= 0"},
            ] + ([{"name": "dist_center_km", "type": "float32", "range": "[0.0, inf)"}] if "dist_center_km" in feature_names else []),
            "target": {"name": "lst", "type": "float32", "unit": "celsius"},
        },
        "evaluation_metrics": evaluation_metrics,
        "s3_artifact_uri": s3_artifact_uri,
        "s3_dataset_uri": s3_dataset_uri,
        "training_job_name": training_job_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_environment": {
            "framework": "pytorch" if model_type.lower() == "pinn" else "scikit-learn",
            "compute_device": "cpu",
            "sagemaker_compatible": True,
        },
    }


def prepare_training_dataset_s3(
    city: str,
    storage_adapter: Optional[StorageAdapter] = None,
    s3_bucket: Optional[str] = None,
    s3_prefix: str = "urban-iq",
) -> str:
    """
    Ensures the city training dataset (zones GeoJSON) is uploaded to S3.
    Returns the S3 URI for the training channel: s3://<bucket>/<prefix>/<city>/train/
    """
    clean_city = city.lower()
    adapter = storage_adapter or get_storage_adapter()
    
    local_geojson = processed_dir(clean_city) / f"{clean_city}_zones.geojson"
    if not local_geojson.exists():
        raise FileNotFoundError(f"Local processed zones not found at {local_geojson}")

    bucket = s3_bucket or getattr(adapter, "bucket_name", None) or os.getenv("URBAN_HEAT_S3_BUCKET")
    if not bucket:
        # Fallback to local path if running completely offline without S3
        return str(local_geojson.parent)

    dest_key = f"{s3_prefix}/{clean_city}/sagemaker/input/train/{clean_city}_zones.geojson"
    logger.info("Staging training dataset to S3: s3://%s/%s", bucket, dest_key)
    adapter.upload_file(local_geojson, dest_key)

    return f"s3://{bucket}/{s3_prefix}/{clean_city}/sagemaker/input/train/"


def package_and_upload_model_artifacts(
    model_dir: Path | str,
    city: str,
    model_type: str,
    storage_adapter: Optional[StorageAdapter] = None,
    version: str = DEFAULT_MODEL_VERSION,
    s3_bucket: Optional[str] = None,
    s3_prefix: str = "urban-iq",
) -> Dict[str, Any]:
    """
    Packages model artifacts into a standard SageMaker model.tar.gz archive,
    records version metadata, and uploads to S3.
    """
    clean_city = city.lower()
    src_dir = Path(model_dir)
    if not src_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {src_dir}")

    adapter = storage_adapter or get_storage_adapter()
    bucket = s3_bucket or getattr(adapter, "bucket_name", None) or os.getenv("URBAN_HEAT_S3_BUCKET")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tar_path = Path(tmp_dir) / "model.tar.gz"
        
        # Package directory contents into model.tar.gz
        with tarfile.open(tar_path, "w:gz") as tar:
            for item in src_dir.iterdir():
                tar.add(item, arcname=item.name)

        archive_size = tar_path.stat().st_size
        logger.info("Packaged model.tar.gz (%d bytes) from %s", archive_size, src_dir)

        if not bucket:
            # If purely local mode, copy tar.gz to local model dir
            local_tar = src_dir / "model.tar.gz"
            shutil.copy2(tar_path, local_tar)
            return {
                "storage": "LOCAL",
                "local_path": str(local_tar),
                "archive_size_bytes": archive_size,
                "version": version,
            }

        s3_key = f"{s3_prefix}/{clean_city}/sagemaker/models/{model_type}/v{version}/model.tar.gz"
        logger.info("Uploading model archive to s3://%s/%s", bucket, s3_key)
        adapter.upload_file(tar_path, s3_key)

        # Upload metadata JSON alongside tar.gz
        meta_local = src_dir / "model_metadata.json"
        if meta_local.exists():
            meta_key = f"{s3_prefix}/{clean_city}/sagemaker/models/{model_type}/v{version}/model_metadata.json"
            adapter.upload_file(meta_local, meta_key)

        return {
            "storage": "S3",
            "bucket": bucket,
            "s3_key": s3_key,
            "s3_uri": f"s3://{bucket}/{s3_key}",
            "archive_size_bytes": archive_size,
            "version": version,
        }


def verify_local_inference(model_path_or_dir: Path | str) -> Dict[str, Any]:
    """
    Loads a trained SageMaker artifact and executes a test inference pass
    to verify compatibility with existing UrbanHeatModel predictions.
    """
    from urban_heat.model import UrbanHeatModel

    p = Path(model_path_or_dir)
    if p.is_dir():
        candidates = [p / "model.joblib", p / "model.pt"]
        chosen = next((c for c in candidates if c.exists()), None)
        if not chosen:
            raise FileNotFoundError(f"No model.joblib or model.pt found in {p}")
        model_file = chosen
    else:
        model_file = p

    logger.info("Verifying local inference with model artifact: %s", model_file)
    model = UrbanHeatModel(model_path=model_file)

    # Test sample features (NDVI=0.25, NDBI=0.15, dist_center_km=1.5)
    test_ndvi = [0.25, 0.45]
    test_ndbi = [0.15, 0.05]
    test_dist = [1.5, 2.2]

    import pandas as pd
    sim_res = model.simulate(
        current_ndvi=pd.Series(test_ndvi),
        current_ndbi=pd.Series(test_ndbi),
        dist_center_km=pd.Series(test_dist),
        delta_ndvi=0.15,
        delta_ndbi=0.0,
    )

    preds = sim_res["new_lst_pred"].tolist()
    cooling = sim_res["lst_change"].tolist()

    logger.info("Inference test passed. Sample predictions: %s, Cooling deltas: %s", preds, cooling)

    return {
        "status": "VERIFIED",
        "model_file": str(model_file),
        "sample_predictions": [round(p, 2) for p in preds],
        "sample_cooling_deltas": [round(c, 2) for c in cooling],
        "physics_monotonic_cooling": all(c <= 1e-4 for c in cooling),
    }
