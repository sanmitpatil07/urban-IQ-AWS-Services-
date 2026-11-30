"""
AWS Lambda Entrypoint for urban-iq-s3-validator.

Deployable standalone Lambda handler.
Reuses urban_heat.lambda_validator when available, or executes as a self-contained
zero-dependency AWS Lambda module using boto3 pre-installed in the Lambda runtime.
"""

import sys
from pathlib import Path

# Ensure src/ is on path if running within repository
src_path = Path(__file__).resolve().parent.parent.parent / "src"
if src_path.exists() and str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

try:
    from urban_heat.lambda_validator import (
        lambda_handler,
        validate_and_register_record,
        compute_event_signature,
        extract_and_validate_metadata,
        SUPPORTED_EXTENSIONS,
        SUPPORTED_CITIES,
        FUNCTION_NAME,
    )
except ImportError:
    # Standalone execution fallback (identical logic if deployed without urban_heat package)
    import hashlib
    import json
    import logging
    import os
    import re
    import urllib.parse
    from datetime import datetime, timezone
    import boto3

    logger = logging.getLogger("urban-iq-s3-validator")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())

    FUNCTION_NAME = "urban-iq-s3-validator"
    SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".geojson", ".json", ".csv"}
    SUPPORTED_CITIES = {
        "pune", "mumbai", "delhi", "bengaluru", "hyderabad",
        "ahmedabad", "chennai", "kolkata", "jaipur", "lucknow"
    }
    _PROCESSED_SIGNATURES = set()

    def _get_s3_client():
        return boto3.client("s3")

    def get_file_type_classification(file_extension: str) -> str:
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

    def compute_event_signature(bucket: str, key: str, etag: str, version_id=None) -> str:
        raw = f"{bucket}:{key}:{etag}:{version_id or 'null'}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def extract_and_validate_metadata(bucket: str, key: str, head_metadata: dict):
        s3_meta = head_metadata.get("Metadata", {})
        cleaned_key = key.lstrip("/")
        parts = cleaned_key.split("/")
        filename = parts[-1]
        name_no_ext, ext = os.path.splitext(filename)
        if name_no_ext.endswith(".meta"):
            name_no_ext, _ = os.path.splitext(name_no_ext)
        file_type = get_file_type_classification(ext)

        city = s3_meta.get("city") or s3_meta.get("city_name")
        if not city:
            for part in parts:
                if part.lower() in SUPPORTED_CITIES:
                    city = part.lower()
                    break
        if not city and "_" in filename:
            cand = filename.split("_")[0].lower()
            if cand in SUPPORTED_CITIES:
                city = cand

        sensor = s3_meta.get("sensor")
        if not sensor:
            fn_upper = filename.upper()
            if "LC09" in fn_upper or "LANDSAT-9" in fn_upper:
                sensor = "landsat-9"
            elif "LC08" in fn_upper or "LANDSAT-8" in fn_upper:
                sensor = "landsat-8"
            elif "S2A" in fn_upper:
                sensor = "sentinel-2a"
            elif "S2B" in fn_upper:
                sensor = "sentinel-2b"
            elif "sentinel2" in cleaned_key.lower():
                sensor = "sentinel-2"
            elif "landsat" in cleaned_key.lower():
                sensor = "landsat"
            elif "zones.geojson" in filename or "processed" in cleaned_key:
                sensor = "multispectral_derived"

        acq_date = s3_meta.get("acquisition_date") or s3_meta.get("date")
        if not acq_date:
            iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
            if iso_match:
                acq_date = iso_match.group(1)
            else:
                comp_match = re.search(r"[_\-](20\d{2})(\d{2})(\d{2})[_\.\-]", filename)
                if not comp_match:
                    comp_match = re.search(r"_(20\d{2})(\d{2})(\d{2})", filename)
                if comp_match:
                    acq_date = f"{comp_match.group(1)}-{comp_match.group(2)}-{comp_match.group(3)}"
                elif "processed" in cleaned_key:
                    last_mod = head_metadata.get("LastModified")
                    acq_date = last_mod.strftime("%Y-%m-%d") if hasattr(last_mod, "strftime") else datetime.now(timezone.utc).strftime("%Y-%m-%d")

        dataset_name = s3_meta.get("dataset_name") or name_no_ext
        extracted = {
            "dataset_name": dataset_name,
            "city": city.lower() if city else None,
            "sensor": sensor.lower() if sensor else None,
            "acquisition_date": acq_date,
            "file_type": file_type,
            "s3_object_key": cleaned_key,
        }
        missing = [k for k in ["dataset_name", "city", "sensor", "acquisition_date", "file_type", "s3_object_key"] if not extracted.get(k)]
        return extracted, len(missing) == 0, missing

    def validate_and_register_record(record: dict, s3_client):
        event_name = record.get("eventName", "")
        if not event_name.startswith("ObjectCreated:"):
            return {"status": "SKIPPED", "valid": False, "reason": f"Ignored event type: {event_name}"}

        s3_info = record.get("s3", {})
        bucket = s3_info.get("bucket", {}).get("name")
        raw_key = s3_info.get("object", {}).get("key", "")
        if not bucket or not raw_key:
            return {"status": "INVALID_EVENT", "valid": False, "reason": "Missing bucket or key"}

        key = urllib.parse.unquote_plus(raw_key).lstrip("/")
        _, ext = os.path.splitext(key)
        if ext.lower() not in SUPPORTED_EXTENSIONS:
            return {
                "status": "REJECTED_UNSUPPORTED_EXTENSION",
                "valid": False,
                "error": f"File extension '{ext.lower()}' is not supported.",
            }

        try:
            head = s3_client.head_object(Bucket=bucket, Key=key)
        except Exception as err:
            err_str = str(err)
            if "404" in err_str or "NoSuchKey" in err_str:
                return {"status": "OBJECT_NOT_FOUND", "valid": False, "error": f"S3 object does not exist: s3://{bucket}/{key}"}
            elif "403" in err_str or "AccessDenied" in err_str:
                return {"status": "ACCESS_DENIED", "valid": False, "error": f"Access Denied on s3://{bucket}/{key}."}
            raise

        etag = head.get("ETag", "").strip('"')
        version_id = head.get("VersionId")
        sig = compute_event_signature(bucket, key, etag, version_id)
        if sig in _PROCESSED_SIGNATURES:
            return {"status": "DUPLICATE_IGNORED", "valid": True, "message": "Duplicate event ignored"}
        _PROCESSED_SIGNATURES.add(sig)

        metadata, is_valid, missing = extract_and_validate_metadata(bucket, key, head)
        if not is_valid:
            return {"status": "INVALID_METADATA", "valid": False, "missing_fields": missing, "error": f"Missing: {', '.join(missing)}"}

        catalog_id = f"{metadata['city']}/{metadata['sensor']}/{metadata['dataset_name']}"
        reg = {
            "catalog_id": catalog_id,
            "metadata": metadata,
            "bucket": bucket,
            "key": key,
            "size_bytes": head.get("ContentLength", 0),
            "etag": etag,
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        return {"status": "VALIDATED_AND_REGISTERED", "valid": True, "catalog_id": catalog_id, "registration": reg}

    def lambda_handler(event, context=None):
        if not isinstance(event, dict) or "Records" not in event:
            return {"statusCode": 400, "body": json.dumps({"status": "ERROR", "error": "Invalid event"})}
        records = event.get("Records", [])
        if not records:
            return {"statusCode": 200, "body": json.dumps({"status": "NOOP", "summary": {"total": 0}})}

        client = _get_s3_client()
        results = [validate_and_register_record(r, client) for r in records]
        val_count = sum(1 for r in results if r.get("valid"))
        inval_count = sum(1 for r in results if not r.get("valid") and r.get("status") != "SKIPPED")
        status_code = 200 if inval_count == 0 else 400
        return {
            "statusCode": status_code,
            "headers": {"Content-Type": "application/json", "X-Urban-IQ-Function": FUNCTION_NAME},
            "body": json.dumps({"status": "SUCCESS" if inval_count == 0 else "VALIDATION_FAILED", "results": results}),
        }
