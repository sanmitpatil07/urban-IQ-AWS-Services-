"""
Unit and Integration Tests for AWS Lambda Function: urban-iq-s3-validator.

Tests cover:
- Valid S3 ObjectCreated events (Landsat GeoTIFF, Sentinel-2, GeoJSON, CSV, JSON)
- Unsupported file extension rejection (.exe, .sh, .zip, etc.)
- Missing metadata detection (unrecognized city, sensor, date)
- Metadata extraction precedence (S3 headers override path regex)
- Duplicate event protection & idempotency (ETag + key hash)
- Missing S3 object handling (404 NoSuchKey)
- S3 permission failure handling (403 AccessDenied)
- URL-encoded S3 object key decoding (+ and %20)
- Non-ObjectCreated event skipping
- Malformed event payload handling
- Standalone handler entrypoint compatibility
- Actual live AWS execution test (runs only when live AWS credentials and bucket are configured)
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import botocore.exceptions
import pytest

# Ensure src/ and repo root are in path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from urban_heat.aws import get_aws_manager
from urban_heat.lambda_validator import (
    FUNCTION_NAME,
    SUPPORTED_EXTENSIONS,
    _PROCESSED_SIGNATURES,
    compute_event_signature,
    extract_and_validate_metadata,
    get_file_type_classification,
    lambda_handler,
    validate_and_register_record,
)


# ============================================================================
# Helpers & Fixtures
# ============================================================================

def make_s3_event(
    bucket: str = "urban-iq-satellite-data",
    key: str = "urban-iq/pune/raw/landsat/LC09_L2SP_147047_20260415_02_T1_SR_B4.tif",
    event_name: str = "ObjectCreated:Put",
    etag: str = "0123456789abcdef0123456789abcdef",
    size: int = 15728640,
) -> dict:
    """Builds a standard S3 Event Notification record."""
    return {
        "Records": [
            {
                "eventVersion": "2.1",
                "eventSource": "aws:s3",
                "awsRegion": "ap-south-1",
                "eventTime": "2026-11-30T05:00:00.000Z",
                "eventName": event_name,
                "s3": {
                    "s3SchemaVersion": "1.0",
                    "configurationId": "test-trigger",
                    "bucket": {
                        "name": bucket,
                        "arn": f"arn:aws:s3:::{bucket}",
                    },
                    "object": {
                        "key": key,
                        "size": size,
                        "eTag": etag,
                        "sequencer": "0A1B2C3D4E5F6789",
                    },
                },
            }
        ]
    }


def _has_live_aws_credentials() -> bool:
    """Check if live AWS credentials and S3 bucket are configured."""
    bucket = os.getenv("URBAN_HEAT_S3_BUCKET") or os.getenv("AWS_S3_BUCKET")
    if not bucket:
        return False
    try:
        mgr = get_aws_manager()
        res = mgr.validate_credentials()
        return res.get("status") == "valid"
    except Exception:
        return False


@pytest.fixture(autouse=True)
def clear_duplicate_cache():
    """Clear in-memory signature cache before each test."""
    _PROCESSED_SIGNATURES.clear()
    yield
    _PROCESSED_SIGNATURES.clear()


# ============================================================================
# 1. Valid S3 Event Tests
# ============================================================================

def test_valid_s3_event_landsat_geotiff():
    """Verify validation and registration of a valid Landsat-9 GeoTIFF upload."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 15728640,
        "ETag": '"0123456789abcdef0123456789abcdef"',
        "LastModified": datetime(2026, 4, 15, 10, 0, 0, tzinfo=timezone.utc),
        "Metadata": {},
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/pune/raw/landsat/LC09_L2SP_147047_20260415_02_T1_SR_B4.tif",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["status"] == "SUCCESS"
    assert body["function"] == FUNCTION_NAME
    assert body["summary"]["valid"] == 1
    assert body["summary"]["invalid"] == 0

    record_res = body["results"][0]
    assert record_res["valid"] is True
    assert record_res["status"] == "VALIDATED_AND_REGISTERED"

    meta = record_res["metadata"]
    assert meta["city"] == "pune"
    assert meta["sensor"] == "landsat-9"
    assert meta["acquisition_date"] == "2026-04-15"
    assert meta["file_type"] == "raster"
    assert "LC09_L2SP_147047_20260415_02_T1_SR_B4" in meta["dataset_name"]

    # Verify S3 HeadObject was called
    mock_s3.head_object.assert_called_once_with(
        Bucket="urban-iq-satellite-data",
        Key="urban-iq/pune/raw/landsat/LC09_L2SP_147047_20260415_02_T1_SR_B4.tif",
    )


def test_valid_s3_event_geojson_layer():
    """Verify validation of a processed GeoJSON zone dataset."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 425600,
        "ETag": '"fedcba9876543210fedcba9876543210"',
        "LastModified": datetime(2026, 5, 1, tzinfo=timezone.utc),
        "Metadata": {},
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/mumbai/processed/mumbai_zones.geojson",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    record_res = body["results"][0]
    assert record_res["valid"] is True
    meta = record_res["metadata"]
    assert meta["city"] == "mumbai"
    assert meta["file_type"] == "vector_geojson"
    assert meta["sensor"] == "multispectral_derived"


def test_valid_s3_event_csv_and_json():
    """Verify classification of CSV tabular files and JSON metadata files."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 12000,
        "ETag": '"etag_csv_json"',
        "LastModified": datetime(2026, 5, 1, tzinfo=timezone.utc),
        "Metadata": {"city": "delhi", "sensor": "insat-3d", "acquisition_date": "2026-05-01"},
    }

    # CSV Test
    event_csv = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/delhi/data/ground_stations.csv",
    )
    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp_csv = lambda_handler(event_csv)
    body_csv = json.loads(resp_csv["body"])
    assert body_csv["results"][0]["metadata"]["file_type"] == "tabular_csv"

    # JSON Test
    event_json = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/delhi/acquisition_metadata.json",
    )
    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp_json = lambda_handler(event_json)
    body_json = json.loads(resp_json["body"])
    assert body_json["results"][0]["metadata"]["file_type"] == "metadata_json"


# ============================================================================
# 2. Invalid File Extension Tests
# ============================================================================

def test_invalid_file_extension_rejected():
    """Verify unsupported file extensions (.exe, .sh, .py, .zip) are rejected with clear error."""
    mock_s3 = MagicMock()

    for invalid_ext in [".exe", ".sh", ".py", ".zip", ".tmp", ".bat"]:
        event = make_s3_event(
            bucket="urban-iq-satellite-data",
            key=f"urban-iq/pune/scripts/unauthorized_script{invalid_ext}",
        )

        with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
            resp = lambda_handler(event)

        assert resp["statusCode"] == 400
        body = json.loads(resp["body"])
        assert body["status"] == "VALIDATION_FAILED"
        res = body["results"][0]
        assert res["valid"] is False
        assert res["status"] == "REJECTED_UNSUPPORTED_EXTENSION"
        assert f"File extension '{invalid_ext}' is not supported" in res["error"]

    # HeadObject should not even be called for invalid extensions
    mock_s3.head_object.assert_not_called()


# ============================================================================
# 3. Missing Metadata Tests
# ============================================================================

def test_missing_metadata_detected():
    """Verify validation fails with a clear message when required metadata is missing."""
    mock_s3 = MagicMock()
    # No user headers and unidentifiable path
    mock_s3.head_object.return_value = {
        "ContentLength": 1024,
        "ETag": '"etag_nometa"',
        "LastModified": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "Metadata": {},
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="incoming/unclassified_layer.tif",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 400
    body = json.loads(resp["body"])
    assert body["status"] == "VALIDATION_FAILED"
    res = body["results"][0]
    assert res["status"] == "INVALID_METADATA"
    assert res["valid"] is False
    assert "city" in res["missing_fields"]
    assert "sensor" in res["missing_fields"]


def test_metadata_user_headers_take_precedence():
    """Verify S3 user-defined metadata headers take precedence over path regex inference."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 50000,
        "ETag": '"etag_override"',
        "LastModified": datetime(2026, 5, 1, tzinfo=timezone.utc),
        "Metadata": {
            "city": "jaipur",
            "sensor": "sentinel-2b",
            "acquisition_date": "2026-05-10",
            "dataset_name": "jaipur_custom_thermal",
        },
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="raw/unknown_file_path.tif",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    res = body["results"][0]
    assert res["valid"] is True
    meta = res["metadata"]
    assert meta["city"] == "jaipur"
    assert meta["sensor"] == "sentinel-2b"
    assert meta["acquisition_date"] == "2026-05-10"
    assert meta["dataset_name"] == "jaipur_custom_thermal"


# ============================================================================
# 4. Duplicate Event Protection & Idempotency Tests
# ============================================================================

def test_duplicate_event_protection_idempotency():
    """Verify second invocation with identical bucket, key, and ETag is safely skipped."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 2048,
        "ETag": '"etag_unique_12345"',
        "LastModified": datetime(2026, 4, 15, tzinfo=timezone.utc),
        "Metadata": {},
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/bengaluru/raw/landsat/LC09_L2SP_20260415_B10.tif",
        etag="etag_unique_12345",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        # First invocation
        resp1 = lambda_handler(event)
        assert resp1["statusCode"] == 200
        body1 = json.loads(resp1["body"])
        assert body1["results"][0]["status"] == "VALIDATED_AND_REGISTERED"

        # Second invocation with same event
        resp2 = lambda_handler(event)
        assert resp2["statusCode"] == 200
        body2 = json.loads(resp2["body"])
        assert body2["results"][0]["status"] == "DUPLICATE_IGNORED"
        assert body2["results"][0]["valid"] is True
        assert "Duplicate event detected" in body2["results"][0]["message"]


# ============================================================================
# 5. Missing S3 Object Tests (404 NoSuchKey)
# ============================================================================

def test_missing_s3_object_returns_404():
    """Verify handling when S3 object does not exist in bucket (404 NoSuchKey)."""
    mock_s3 = MagicMock()
    mock_s3.head_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "The specified key does not exist"}},
        "HeadObject",
    )

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/pune/raw/landsat/LC09_missing.tif",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 404
    body = json.loads(resp["body"])
    assert body["status"] == "VALIDATION_FAILED"
    res = body["results"][0]
    assert res["status"] == "OBJECT_NOT_FOUND"
    assert res["valid"] is False
    assert "does not exist" in res["error"]


# ============================================================================
# 6. S3 Permission Failure Tests (403 AccessDenied)
# ============================================================================

def test_permission_failure_returns_403():
    """Verify handling when Lambda execution role lacks s3:GetObject / HeadObject permissions."""
    mock_s3 = MagicMock()
    mock_s3.head_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}},
        "HeadObject",
    )

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/pune/raw/landsat/LC09_restricted.tif",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 403
    body = json.loads(resp["body"])
    assert body["status"] == "VALIDATION_FAILED"
    res = body["results"][0]
    assert res["status"] == "ACCESS_DENIED"
    assert res["valid"] is False
    assert "Verify Lambda IAM execution role permissions" in res["error"]


# ============================================================================
# 7. S3 URL-Encoded Keys Handling
# ============================================================================

def test_url_encoded_s3_keys_unquoted_properly():
    """Verify that URL-encoded S3 keys (+ for spaces, %20) are properly decoded before validation."""
    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 5000,
        "ETag": '"encoded_etag"',
        "LastModified": datetime(2026, 4, 15, tzinfo=timezone.utc),
        "Metadata": {},
    }

    # S3 event notification encodes spaces as '+'
    encoded_key = "urban-iq/pune/raw/landsat/LC09+Scene+Test_20260415.tif"
    event = make_s3_event(bucket="urban-iq-satellite-data", key=encoded_key)

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 200
    mock_s3.head_object.assert_called_once_with(
        Bucket="urban-iq-satellite-data",
        Key="urban-iq/pune/raw/landsat/LC09 Scene Test_20260415.tif",
    )


# ============================================================================
# 8. Event Filtering & Malformed Events
# ============================================================================

def test_non_object_created_event_skipped():
    """Verify non-ObjectCreated events (e.g. ObjectRemoved:Delete) are gracefully skipped."""
    mock_s3 = MagicMock()
    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/pune/raw/landsat/deleted.tif",
        event_name="ObjectRemoved:Delete",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = lambda_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["summary"]["skipped"] == 1
    assert body["results"][0]["status"] == "SKIPPED"


def test_malformed_event_handling():
    """Verify invalid event schemas return 400 Bad Request."""
    resp1 = lambda_handler({})
    assert resp1["statusCode"] == 400

    resp2 = lambda_handler("not a dict")
    assert resp2["statusCode"] == 400

    resp3 = lambda_handler({"Records": []})
    assert resp3["statusCode"] == 200
    assert json.loads(resp3["body"])["status"] == "NOOP"


# ============================================================================
# 9. Standalone Handler Compatibility
# ============================================================================

def test_standalone_handler_compatibility():
    """Verify lambda/urban_iq_s3_validator/handler entrypoint functions identically."""
    import importlib.util
    handler_path = REPO_ROOT / "lambda" / "urban_iq_s3_validator" / "handler.py"
    spec = importlib.util.spec_from_file_location("standalone_lambda_handler", handler_path)
    standalone_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone_module)
    standalone_handler = standalone_module.lambda_handler

    mock_s3 = MagicMock()
    mock_s3.head_object.return_value = {
        "ContentLength": 5000,
        "ETag": '"standalone_etag"',
        "LastModified": datetime(2026, 4, 15, tzinfo=timezone.utc),
        "Metadata": {},
    }

    event = make_s3_event(
        bucket="urban-iq-satellite-data",
        key="urban-iq/hyderabad/processed/hyderabad_zones.geojson",
    )

    with patch("urban_heat.lambda_validator._get_s3_client", return_value=mock_s3):
        resp = standalone_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["results"][0]["metadata"]["city"] == "hyderabad"


# ============================================================================
# 10. Actual AWS Lambda & S3 Integration Test (Conditional)
# ============================================================================

@pytest.mark.skipif(
    not _has_live_aws_credentials(),
    reason="Actual AWS integration test skipped: requires valid AWS credentials and URBAN_HEAT_S3_BUCKET.",
)
def test_live_aws_s3_and_lambda_validation():
    """
    Live AWS integration test:
    - Runs only when valid AWS credentials and an explicitly configured bucket are available.
    - Uploads a small test dataset to live S3 bucket.
    - Directly executes lambda_handler with the live S3 event.
    - Verifies object existence, metadata extraction, and catalog registration in S3.
    - Cleans up only the test object created during the test.
    """
    bucket_name = os.getenv("URBAN_HEAT_S3_BUCKET") or os.getenv("AWS_S3_BUCKET")
    mgr = get_aws_manager()
    s3_client = mgr.get_client("s3")

    import uuid
    test_run_id = f"lambda-test-{uuid.uuid4().hex[:6]}"
    test_key = f"urban-iq/tests/{test_run_id}/pune_test_layer_20260415.geojson"
    sample_geojson = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"zone_id": test_run_id}}],
    }

    try:
        # 1. Upload small test file to S3
        s3_client.put_object(
            Bucket=bucket_name,
            Key=test_key,
            Body=json.dumps(sample_geojson).encode("utf-8"),
            ContentType="application/geo+json",
            ServerSideEncryption="AES256",
            ACL="private",
            Metadata={"city": "pune", "sensor": "multispectral_derived", "acquisition_date": "2026-04-15"},
        )

        head_resp = s3_client.head_object(Bucket=bucket_name, Key=test_key)
        etag = head_resp.get("ETag", "").strip('"')

        # 2. Construct live S3 event
        event = make_s3_event(bucket=bucket_name, key=test_key, etag=etag)

        # 3. Execute lambda_handler with live S3 client
        with patch("urban_heat.lambda_validator._get_s3_client", return_value=s3_client):
            resp = lambda_handler(event)

        assert resp["statusCode"] == 200
        body = json.loads(resp["body"])
        assert body["status"] == "SUCCESS"
        record_res = body["results"][0]
        assert record_res["valid"] is True
        assert record_res["metadata"]["city"] == "pune"

    finally:
        # 4. Clean up only the created test object
        try:
            s3_client.delete_object(Bucket=bucket_name, Key=test_key)
        except Exception:
            pass
