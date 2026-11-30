"""
AWS Lambda / Container Integration Runner for Urban-IQ Geospatial Pipeline.
Function Name: urban-iq-pipeline-runner

Role:
Configurable integration trigger invoked by AWS Step Functions (Task: TriggerGeospatialProcessing).
Coordinates the execution of the existing Urban-IQ geospatial pipeline (LST, NDVI, NDBI, zonal stats)
without replacing the pipeline calculations.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

# Ensure src/ is on path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
src_path = REPO_ROOT / "src"
if src_path.exists() and str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

try:
    from urban_heat.monitoring import get_structured_logger, log_event
    logger = get_structured_logger("urban-iq-pipeline-runner")
except ImportError:
    logger = logging.getLogger("urban_heat.pipeline_runner")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s [%(name)s]: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    def log_event(*args, **kwargs):
        pass

FUNCTION_NAME = "urban-iq-pipeline-runner"


def run_pipeline_for_city(
    city: str,
    s3_bucket: str,
    s3_key: str,
    save_rasters: bool = True,
    execution_id: str = "",
) -> Dict[str, Any]:
    """
    Executes or triggers the existing Urban-IQ geospatial processing pipeline
    and registers output references.
    """
    start_time = time.time()
    city_clean = city.lower().strip()

    log_event(
        logger,
        service_name=FUNCTION_NAME,
        stage="PREPROCESSING",
        status="START",
        message=f"Starting geospatial pipeline calculation for {city_clean}",
        city=city_clean,
        dataset_id=os.path.basename(s3_key),
        execution_id=execution_id,
    )

    # Verify city configuration can be loaded
    from urban_heat.config import load_city_config
    config = load_city_config(city_clean)

    # Initialize S3 storage adapter if S3 bucket is configured
    from urban_heat.storage import S3StorageAdapter, LocalStorageAdapter
    if s3_bucket:
        try:
            adapter = S3StorageAdapter(bucket_name=s3_bucket)
        except Exception:
            adapter = LocalStorageAdapter()
    else:
        adapter = LocalStorageAdapter()

    # Execute processing pipeline
    from urban_heat.process import process_city
    out_geojson = process_city(config, storage_adapter=adapter, save_rasters=save_rasters)

    duration_ms = int((time.time() - start_time) * 1000)

    # Count zones if file exists
    zones_count = 0
    if out_geojson and out_geojson.exists():
        try:
            with open(out_geojson, "r", encoding="utf-8") as f:
                geo_data = json.load(f)
                zones_count = len(geo_data.get("features", []))
        except Exception:
            pass

    prefix = os.getenv("URBAN_HEAT_S3_PREFIX", "urban-iq").strip("/")
    base_uri = f"s3://{s3_bucket}/{prefix}/{city_clean}/processed" if s3_bucket else str(out_geojson.parent)

    outputs = {
        "zones_geojson": f"{base_uri}/{city_clean}_zones.geojson",
        "lst_raster": f"{base_uri}/{city_clean}_lst.tif" if save_rasters else None,
        "ndvi_raster": f"{base_uri}/{city_clean}_ndvi.tif" if save_rasters else None,
        "ndbi_raster": f"{base_uri}/{city_clean}_ndbi.tif" if save_rasters else None,
    }

    log_event(
        logger,
        service_name=FUNCTION_NAME,
        stage="PREPROCESSING",
        status="SUCCESS",
        message=f"Geospatial pipeline completed for {city_clean} ({zones_count} zones)",
        city=city_clean,
        dataset_id=os.path.basename(s3_key),
        execution_id=execution_id,
        duration_ms=duration_ms,
    )

    return {
        "status": "COMPLETED",
        "city": city_clean,
        "execution_id": execution_id,
        "zones_count": zones_count,
        "duration_ms": duration_ms,
        "outputs": outputs,
    }


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """
    Step Functions Lambda task handler for pipeline execution.
    """
    logger.info("urban-iq-pipeline-runner invoked. Event: %s", json.dumps(event, default=str))

    city = event.get("city")
    dataset_name = event.get("dataset_name")
    s3_bucket = event.get("s3_bucket")
    s3_key = event.get("s3_key")
    save_rasters = event.get("save_rasters", True)
    execution_id = event.get("execution_id", f"exec-{int(time.time())}")

    if not city or not s3_bucket:
        logger.error("Missing required pipeline execution parameters: city=%s, s3_bucket=%s", city, s3_bucket)
        return {
            "statusCode": 400,
            "body": json.dumps({
                "status": "FAILED",
                "error": "Missing required parameters: city and s3_bucket are required.",
                "execution_id": execution_id,
            }),
        }

    try:
        result = run_pipeline_for_city(
            city=city,
            s3_bucket=s3_bucket,
            s3_key=s3_key,
            save_rasters=save_rasters,
            execution_id=execution_id,
        )

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "X-Urban-IQ-Function": FUNCTION_NAME,
            },
            "body": json.dumps(result),
        }

    except Exception as err:
        log_event(
            logger,
            service_name=FUNCTION_NAME,
            stage="PREPROCESSING",
            status="FAILURE",
            message=f"Geospatial pipeline processing failed for city '{city}'",
            city=city,
            dataset_id=dataset_name,
            execution_id=execution_id,
            error=err,
            level="ERROR",
        )
        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "X-Urban-IQ-Function": FUNCTION_NAME,
            },
            "body": json.dumps({
                "status": "FAILED",
                "error": f"Pipeline processing failed: {err}",
                "city": city,
                "execution_id": execution_id,
            }),
        }
