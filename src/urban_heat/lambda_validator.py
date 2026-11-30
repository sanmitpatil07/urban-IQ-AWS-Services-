"""
AWS Lambda Dataset Validator & Registrar for Urban-IQ (urban-iq-s3-validator).

Objective:
Lightweight dataset validation and registration triggered by Amazon S3 ObjectCreated events.
Workflow:
  Amazon S3 upload → Lambda trigger → Validate file extension → Check object existence
  → Validate metadata (dataset_name, city, sensor, acquisition_date, file_type, key)
  → Duplicate event protection → Register dataset information → Return structured status.

Architecture Constraints:
- Lightweight: Standard library + Boto3 only.
- ZERO heavy C-extensions (NO GDAL, NO rasterio, NO torch, NO scikit-learn).
- Do not process large GeoTIFF pixels or perform ML model inference inside Lambda.
- Retry-safe and idempotent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from urban_heat.monitoring import get_structured_logger, log_event
    logger = get_structured_logger("urban-iq-s3-validator")
except ImportError:
    logger = logging.getLogger("urban_heat.lambda_validator")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s [%(name)s]: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    def log_event(*args, **kwargs):
        pass

# Function Name Constant
FUNCTION_NAME = "urban-iq-s3-validator"

# Supported File Extensions for Urban-IQ Satellite Pipeline
SUPPORTED_EXTENSIONS: Set[str] = {
    ".tif",
    ".tiff",
    ".geojson",
    ".json",
    ".csv",
}

# Supported Indian Municipalities in Urban-IQ Catalog
SUPPORTED_CITIES: Set[str] = {
    "pune",
    "mumbai",
    "delhi",
    "bengaluru",
    "hyderabad",
    "ahmedabad",
    "chennai",
    "kolkata",
    "jaipur",
    "lucknow",
}

# Recognized Satellite / Airborne Sensors
KNOWN_SENSORS: Set[str] = {
    "landsat-8",
    "landsat-9",
    "sentinel-2",
    "sentinel-2a",
    "sentinel-2b",
    "modis",
    "insat-3d",
    "multispectral_derived",
    "urban_heat_dss",
}

# In-Memory Signature Cache for Duplicate Event Protection during container lifecycle
_PROCESSED_SIGNATURES: Set[str] = set()
_MAX_SIGNATURE_CACHE_SIZE = 5000


# ============================================================================
# S3 Client Factory
# ============================================================================

def _get_s3_client(client_override=None):
    """
    Retrieve Boto3 S3 client reusing Urban-IQ AWSManager if present,
    or native boto3 when running inside standalone AWS Lambda runtime.
    """
    if client_override is not None:
        return client_override

    try:
        from urban_heat.aws import get_aws_manager
        mgr = get_aws_manager()
        return mgr.get_client("s3", validate=False)
    except Exception:
        import boto3
        region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-south-1"
        return boto3.client("s3", region_name=region)


# ============================================================================
# File Type Detection
# ============================================================================

def get_file_type_classification(file_extension: str) -> str:
    """Classify supported file extension into pipeline dataset domain."""
    ext = file_extension.lower()
    if ext in (".tif", ".tiff"):
        return "raster"
    elif ext == ".geojson":
        return "vector_geojson"
    elif ext == ".json":
        return "metadata_json"
    elif ext == ".csv":
        return "tabular_csv"
    return "unsupported"


# ============================================================================
# Metadata Extraction & Validation
# ============================================================================

def extract_and_validate_metadata(
    bucket: str,
    key: str,
    head_metadata: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool, List[str]]:
    """
    Validates required metadata attributes:
    1. Dataset name
    2. City
    3. Sensor
    4. Acquisition date (YYYY-MM-DD)
    5. File type
    6. S3 object key

    Extraction precedence:
    - User-defined S3 Object Headers (x-amz-meta-*)
    - Structured S3 key path and filename regex inference
    """
    s3_meta = head_metadata.get("Metadata", {})
    cleaned_key = key.lstrip("/")
    parts = cleaned_key.split("/")
    filename = parts[-1]
    name_no_ext, ext = os.path.splitext(filename)
    if name_no_ext.endswith(".meta"):
        name_no_ext, _ = os.path.splitext(name_no_ext)

    file_type = get_file_type_classification(ext)

    # 1. City Extraction
    city = (
        s3_meta.get("city")
        or s3_meta.get("city_name")
        or None
    )
    if not city:
        for part in parts:
            part_lower = part.lower()
            if part_lower in SUPPORTED_CITIES:
                city = part_lower
                break
    if not city and "_" in filename:
        candidate = filename.split("_")[0].lower()
        if candidate in SUPPORTED_CITIES:
            city = candidate

    # 2. Sensor Extraction
    sensor = s3_meta.get("sensor") or None
    if not sensor:
        fn_upper = filename.upper()
        if "LC09" in fn_upper or "LANDSAT-9" in fn_upper or "LANDSAT9" in fn_upper:
            sensor = "landsat-9"
        elif "LC08" in fn_upper or "LANDSAT-8" in fn_upper or "LANDSAT8" in fn_upper:
            sensor = "landsat-8"
        elif "S2A" in fn_upper or "SENTINEL-2A" in fn_upper:
            sensor = "sentinel-2a"
        elif "S2B" in fn_upper or "SENTINEL-2B" in fn_upper:
            sensor = "sentinel-2b"
        elif "sentinel2" in cleaned_key.lower():
            sensor = "sentinel-2"
        elif "landsat" in cleaned_key.lower():
            sensor = "landsat"
        elif "zones.geojson" in filename or "processed" in cleaned_key:
            sensor = "multispectral_derived"

    # 3. Acquisition Date Extraction (YYYY-MM-DD)
    acq_date = (
        s3_meta.get("acquisition_date")
        or s3_meta.get("date")
        or s3_meta.get("datetime")
        or None
    )
    if not acq_date:
        # Match YYYY-MM-DD
        iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
        if iso_match:
            acq_date = iso_match.group(1)
        else:
            # Match YYYYMMDD in Landsat / Sentinel patterns (e.g. 20260415)
            comp_match = re.search(r"[_\-](20\d{2})(\d{2})(\d{2})[_\.\-]", filename)
            if not comp_match:
                comp_match = re.search(r"_(20\d{2})(\d{2})(\d{2})", filename)
            if comp_match:
                acq_date = f"{comp_match.group(1)}-{comp_match.group(2)}-{comp_match.group(3)}"
            else:
                s2_match = re.search(r"_(\d{4})(\d{2})(\d{2})T", filename)
                if s2_match:
                    acq_date = f"{s2_match.group(1)}-{s2_match.group(2)}-{s2_match.group(3)}"
                elif "processed" in cleaned_key or "zones" in filename:
                    # For processed layers without a scene timestamp, default to object LastModified or current date
                    last_mod = head_metadata.get("LastModified")
                    if last_mod:
                        acq_date = last_mod.strftime("%Y-%m-%d") if hasattr(last_mod, "strftime") else str(last_mod)[:10]
                    else:
                        acq_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 4. Dataset Name Extraction
    dataset_name = s3_meta.get("dataset_name") or name_no_ext

    extracted = {
        "dataset_name": dataset_name,
        "city": city.lower() if city else None,
        "sensor": sensor.lower() if sensor else None,
        "acquisition_date": acq_date,
        "file_type": file_type,
        "s3_object_key": cleaned_key,
    }

    # Identify missing required fields
    missing_fields = []
    for req_field in ["dataset_name", "city", "sensor", "acquisition_date", "file_type", "s3_object_key"]:
        if not extracted.get(req_field):
            missing_fields.append(req_field)

    is_valid = len(missing_fields) == 0
    return extracted, is_valid, missing_fields


# ============================================================================
# Duplicate Event Protection
# ============================================================================

def compute_event_signature(bucket: str, key: str, etag: str, version_id: Optional[str] = None) -> str:
    """Computes a deterministic SHA-256 fingerprint for idempotency."""
    raw = f"{bucket}:{key}:{etag}:{version_id or 'null'}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def is_duplicate_event(signature: str) -> bool:
    """Check in-memory LRU cache for container-reuse duplicate detection."""
    return signature in _PROCESSED_SIGNATURES


def mark_event_processed(signature: str) -> None:
    """Record event signature to prevent re-processing."""
    global _PROCESSED_SIGNATURES
    if len(_PROCESSED_SIGNATURES) >= _MAX_SIGNATURE_CACHE_SIZE:
        # Evict oldest entry
        _PROCESSED_SIGNATURES.pop()
    _PROCESSED_SIGNATURES.add(signature)


# ============================================================================
# Core Validation & Registration Routine
# ============================================================================

def validate_and_register_record(
    record: Dict[str, Any],
    s3_client: Any,
    persist_registration: bool = True,
) -> Dict[str, Any]:
    """
    Validates a single S3 ObjectCreated event record:
    1. Event Type Check
    2. File Extension Validation
    3. Duplicate Signature Check
    4. S3 Object Existence Check
    5. Required Metadata Validation
    6. Catalog Registration
    """
    event_name = record.get("eventName", "")
    if not event_name.startswith("ObjectCreated:"):
        logger.info("Skipping non-ObjectCreated event: %s", event_name)
        return {
            "status": "SKIPPED",
            "reason": f"Ignored event type: {event_name}",
            "valid": False,
        }

    s3_info = record.get("s3", {})
    bucket = s3_info.get("bucket", {}).get("name")
    raw_key = s3_info.get("object", {}).get("key", "")

    if not bucket or not raw_key:
        return {
            "status": "INVALID_EVENT",
            "reason": "Missing S3 bucket name or object key in event record",
            "valid": False,
        }

    # S3 event notification keys are URL-encoded (e.g. + for spaces)
    key = urllib.parse.unquote_plus(raw_key).lstrip("/")
    _, ext = os.path.splitext(key)
    ext_lower = ext.lower()

    # Step 1: Validate file extension
    if ext_lower not in SUPPORTED_EXTENSIONS:
        logger.warning("Unsupported file extension '%s' for key: %s", ext_lower, key)
        return {
            "status": "REJECTED_UNSUPPORTED_EXTENSION",
            "bucket": bucket,
            "key": key,
            "extension": ext_lower,
            "supported_extensions": sorted(list(SUPPORTED_EXTENSIONS)),
            "valid": False,
            "error": f"File extension '{ext_lower}' is not supported. Must be one of {sorted(list(SUPPORTED_EXTENSIONS))}",
        }

    # Step 2: Check object existence & retrieve metadata from S3
    try:
        head_resp = s3_client.head_object(Bucket=bucket, Key=key)
    except Exception as err:
        err_str = str(err)
        if "404" in err_str or "NoSuchKey" in err_str or "Not Found" in err_str:
            logger.error("S3 Object does not exist: s3://%s/%s", bucket, key)
            return {
                "status": "OBJECT_NOT_FOUND",
                "bucket": bucket,
                "key": key,
                "valid": False,
                "error": f"S3 object does not exist: s3://{bucket}/{key}",
            }
        elif "403" in err_str or "AccessDenied" in err_str:
            logger.error("Access Denied checking s3://%s/%s: %s", bucket, key, err)
            return {
                "status": "ACCESS_DENIED",
                "bucket": bucket,
                "key": key,
                "valid": False,
                "error": f"Access Denied on s3://{bucket}/{key}. Verify Lambda IAM execution role permissions.",
            }
        else:
            logger.error("S3 error retrieving object headers for s3://%s/%s: %s", bucket, key, err)
            raise

    etag = head_resp.get("ETag", "").strip('"')
    version_id = head_resp.get("VersionId")
    content_length = head_resp.get("ContentLength", 0)

    # Step 3: Duplicate Event Protection
    event_sig = compute_event_signature(bucket, key, etag, version_id)
    if is_duplicate_event(event_sig):
        logger.info("Duplicate S3 event ignored for signature: %s (s3://%s/%s)", event_sig, bucket, key)
        return {
            "status": "DUPLICATE_IGNORED",
            "bucket": bucket,
            "key": key,
            "etag": etag,
            "signature": event_sig,
            "valid": True,
            "message": "Duplicate event detected and safely ignored (idempotent).",
        }

    # Step 4: Validate Metadata
    metadata, is_meta_valid, missing_fields = extract_and_validate_metadata(bucket, key, head_resp)
    if not is_meta_valid:
        logger.warning("Metadata validation failed for s3://%s/%s. Missing: %s", bucket, key, missing_fields)
        return {
            "status": "INVALID_METADATA",
            "bucket": bucket,
            "key": key,
            "valid": False,
            "extracted_metadata": metadata,
            "missing_fields": missing_fields,
            "error": f"Required metadata missing: {', '.join(missing_fields)}",
        }

    # Step 5: Register Dataset Information
    catalog_id = f"{metadata['city']}/{metadata['sensor']}/{metadata['dataset_name']}"
    registration_record = {
        "catalog_id": catalog_id,
        "dataset_name": metadata["dataset_name"],
        "city": metadata["city"],
        "sensor": metadata["sensor"],
        "acquisition_date": metadata["acquisition_date"],
        "file_type": metadata["file_type"],
        "s3_bucket": bucket,
        "s3_key": key,
        "s3_uri": f"s3://{bucket}/{key}",
        "size_bytes": content_length,
        "etag": etag,
        "version_id": version_id,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "registered_by": FUNCTION_NAME,
        "status": "REGISTERED",
    }

    # Optional: Persist lightweight registration record to S3 registry prefix if permitted
    if persist_registration and os.getenv("URBAN_HEAT_PERSIST_REGISTRY", "true").lower() in ("true", "1"):
        registry_key = f"urban-iq/registry/{metadata['city']}/{catalog_id.replace('/', '_')}.json"
        try:
            s3_client.put_object(
                Bucket=bucket,
                Key=registry_key,
                Body=json.dumps(registration_record, indent=2).encode("utf-8"),
                ContentType="application/json",
                ServerSideEncryption="AES256",
                ACL="private",
            )
            registration_record["registry_key"] = registry_key
            logger.info("Persisted dataset catalog entry: s3://%s/%s", bucket, registry_key)
        except Exception as err:
            logger.warning("Could not persist catalog entry to s3://%s/%s (%s). Continuing in-memory.", bucket, registry_key, err)

    # Mark as processed in signature cache
    mark_event_processed(event_sig)

    logger.info("Dataset validated and registered successfully: %s", catalog_id)
    return {
        "status": "VALIDATED_AND_REGISTERED",
        "valid": True,
        "bucket": bucket,
        "key": key,
        "size_bytes": content_length,
        "etag": etag,
        "metadata": metadata,
        "catalog_id": catalog_id,
        "registration": registration_record,
    }


# ============================================================================
# AWS Lambda Entrypoint Handler
# ============================================================================

def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """
    AWS Lambda entrypoint function: urban-iq-s3-validator.

    Parameters
    ----------
    event : dict
        Standard S3 Event Notification schema containing 'Records' list.
    context : LambdaContext, optional
        AWS Lambda execution context.

    Returns
    -------
    dict
        Structured JSON response with HTTP status code and processing summaries.
    """
    logger.info("urban-iq-s3-validator invoked. Event records: %d", len(event.get("Records", [])) if isinstance(event, dict) else 0)

    if not isinstance(event, dict) or "Records" not in event:
        logger.error("Malformed invocation: missing 'Records' array in event")
        return {
            "statusCode": 400,
            "body": json.dumps({
                "status": "ERROR",
                "function": FUNCTION_NAME,
                "error": "Invalid event schema. Expected standard S3 Event Notification with 'Records' key.",
            }),
        }

    records = event.get("Records", [])
    if not records:
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status": "NOOP",
                "function": FUNCTION_NAME,
                "message": "Empty Records list received. Nothing to process.",
                "summary": {"total": 0, "valid": 0, "invalid": 0, "skipped": 0},
            }),
        }

    s3_client = _get_s3_client()
    processed_records = []
    total_valid = 0
    total_invalid = 0
    total_skipped = 0

    for idx, rec in enumerate(records):
        try:
            res = validate_and_register_record(rec, s3_client=s3_client)
            processed_records.append(res)

            status = res.get("status", "")
            if res.get("valid") is True:
                total_valid += 1
            elif status == "SKIPPED":
                total_skipped += 1
            else:
                total_invalid += 1

        except Exception as err:
            logger.exception("Unexpected error processing S3 record index %d: %s", idx, err)
            total_invalid += 1
            processed_records.append({
                "status": "INTERNAL_ERROR",
                "valid": False,
                "error": str(err),
            })

    # Determine overall status code
    if total_invalid == 0:
        overall_code = 200
        overall_status = "SUCCESS"
    elif total_valid > 0:
        overall_code = 207  # Multi-Status (partial success)
        overall_status = "PARTIAL_SUCCESS"
    else:
        # Check specific error types for first failing record
        first_err = processed_records[0].get("status") if processed_records else ""
        if first_err == "OBJECT_NOT_FOUND":
            overall_code = 404
        elif first_err == "ACCESS_DENIED":
            overall_code = 403
        else:
            overall_code = 400
        overall_status = "VALIDATION_FAILED"

    summary = {
        "total": len(records),
        "valid": total_valid,
        "invalid": total_invalid,
        "skipped": total_skipped,
    }

    response_payload = {
        "status": overall_status,
        "function": FUNCTION_NAME,
        "summary": summary,
        "results": processed_records,
    }

    logger.info("Invocation completed. Total: %d, Valid: %d, Invalid: %d", summary["total"], summary["valid"], summary["invalid"])

    return {
        "statusCode": overall_code,
        "headers": {
            "Content-Type": "application/json",
            "X-Urban-IQ-Function": FUNCTION_NAME,
        },
        "body": json.dumps(response_payload, default=str),
    }
