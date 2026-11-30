"""
Manual Integration Test for Amazon S3 Storage Adapter.

Verifies actual, live S3 upload, download, listing, metadata, and deletion operations
when real AWS credentials and an S3 bucket are available.

Usage:
  # Via pytest:
  pytest -v -s tests/test_s3_integration_manual.py

  # Or standalone CLI:
  python tests/test_s3_integration_manual.py [--bucket YOUR_BUCKET] [--region ap-south-1]
"""

import argparse
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

# Ensure src/ is on Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from urban_heat.aws import get_aws_manager, AWSCredentialsMissingError
from urban_heat.storage import S3StorageAdapter

S3_BUCKET_NAME = os.getenv("URBAN_HEAT_S3_BUCKET") or os.getenv("AWS_S3_BUCKET")


def _has_live_aws_credentials() -> bool:
    """Helper to check if real AWS credentials are available for integration test."""
    if not S3_BUCKET_NAME:
        return False
    try:
        mgr = get_aws_manager()
        mgr.validate_credentials()
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_live_aws_credentials(),
    reason=(
        "Live S3 integration test skipped: requires URBAN_HEAT_S3_BUCKET (or AWS_S3_BUCKET) "
        "and valid AWS credentials. Set env vars and run 'pytest tests/test_s3_integration_manual.py' to execute."
    ),
)
def test_live_s3_small_file_roundtrip(tmp_path):
    """
    Requirement 9 Live S3 Integration Test:
    - Upload a small test file.
    - Download it.
    - Compare its contents.
    - Verify its metadata.
    - Delete only the test object created by that test.
    """
    mgr = get_aws_manager()
    identity = mgr.validate_credentials()
    assert identity["status"] == "valid"

    test_run_id = f"test-file-{uuid.uuid4().hex[:8]}"
    adapter = S3StorageAdapter(
        bucket_name=S3_BUCKET_NAME,
        prefix=f"urban-iq-tests/{test_run_id}",
        aws_manager=mgr,
    )

    # 1. Create a small test file locally
    local_file = tmp_path / "small_test_sample.txt"
    test_content = f"Urban-IQ Satellite Test Verification - Run ID: {test_run_id}\nTimestamp: 2026-11-30"
    local_file.write_text(test_content, encoding="utf-8")

    remote_key = "tests/small_test_sample.txt"

    try:
        # Step 1: Upload a small test file
        s3_uri = adapter.upload_file(
            local_path=local_file,
            remote_key=remote_key,
            metadata={"test_run": test_run_id, "environment": "integration-test"},
            content_type="text/plain",
        )
        assert s3_uri.startswith("s3://")
        assert adapter.exists(remote_key) is True

        # Step 2: Download it
        downloaded_file = tmp_path / "downloaded_sample.txt"
        adapter.download_file(remote_key=remote_key, target_local_path=downloaded_file)
        assert downloaded_file.exists()

        # Step 3: Compare its contents
        downloaded_content = downloaded_file.read_text(encoding="utf-8")
        assert downloaded_content == test_content

        # Step 4: Verify its metadata
        meta = adapter.get_metadata(remote_key)
        assert meta["size"] == len(test_content.encode("utf-8"))
        assert meta.get("server_side_encryption") == "AES256"
        assert meta["Metadata"].get("test_run") == test_run_id
        assert meta["Metadata"].get("environment") == "integration-test"

    finally:
        # Step 5: Delete only the test object created by that test
        adapter.delete(remote_key)
        assert adapter.exists(remote_key) is False


@pytest.mark.skipif(
    not _has_live_aws_credentials(),
    reason=(
        "Live S3 integration test skipped: requires URBAN_HEAT_S3_BUCKET (or AWS_S3_BUCKET) "
        "and valid AWS credentials. Set env vars and run 'pytest tests/test_s3_integration_manual.py' to execute."
    ),
)
def test_live_s3_upload_download_roundtrip():
    """Live verification of S3 upload, download, listing, and deletion."""
    mgr = get_aws_manager()
    identity = mgr.validate_credentials()
    assert identity["status"] == "valid"

    test_run_id = f"test-{uuid.uuid4().hex[:8]}"
    adapter = S3StorageAdapter(
        bucket_name=S3_BUCKET_NAME,
        prefix=f"urban-iq-tests/{test_run_id}",
        aws_manager=mgr,
    )

    # 1. Test JSON Upload & Download
    json_key = "telemetry/status.json"
    sample_json = {"run_id": test_run_id, "status": "LIVE_S3_VERIFIED", "source": "NASA/Landsat-9"}
    adapter.upload_json(sample_json, json_key)
    assert adapter.exists(json_key) is True

    downloaded_json = adapter.download_json(json_key)
    assert downloaded_json == sample_json

    # 2. Test GeoJSON Upload & Download
    geojson_key = "partitions/sample_zone.geojson"
    sample_geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "zone_id": f"TEST-{test_run_id}",
                "lst": 33.75,
                "ndvi": 0.42,
                "ndbi": -0.15,
            },
            "geometry": {"type": "Point", "coordinates": [73.8567, 18.5204]},
        }],
    }
    adapter.upload_geojson(sample_geojson, geojson_key)
    assert adapter.exists(geojson_key) is True

    downloaded_geojson = adapter.download_geojson(geojson_key)
    assert downloaded_geojson["type"] == "FeatureCollection"
    props = downloaded_geojson["features"][0]["properties"]
    assert np.isclose(props["lst"], 33.75)
    assert np.isclose(props["ndvi"], 0.42)

    # 3. Test Raster Upload & Download with CRS preservation
    raster_key = "rasters/lst_band.tif"
    raster_data = np.array([[32.1, 33.4], [34.2, 35.0]], dtype=np.float32)
    raster_meta = {
        "crs": "EPSG:32643",
        "transform": [10.0, 0.0, 380000.0, 0.0, -10.0, 2050000.0],
        "nodata": -9999.0,
    }
    adapter.upload_raster(raster_data, raster_key, meta=raster_meta)
    assert adapter.exists(raster_key) is True

    loaded_raster, loaded_meta = adapter.download_raster(raster_key)
    np.testing.assert_allclose(loaded_raster, raster_data)
    assert str(loaded_meta.get("crs")) == "EPSG:32643"

    # 4. Test Listing
    objects = adapter.list_objects("")
    keys = [item["key"] for item in objects]
    assert any(json_key in k for k in keys)
    assert any(geojson_key in k for k in keys)

    # 5. Cleanup Test Objects
    adapter.delete(json_key)
    adapter.delete(geojson_key)
    adapter.delete(raster_key)
    assert adapter.exists(json_key) is False
    assert adapter.exists(geojson_key) is False


def run_manual_cli():
    """Standalone CLI runner for manual S3 integration verification."""
    parser = argparse.ArgumentParser(description="Manual S3 Integration Test for Urban-IQ")
    parser.add_argument("--bucket", default=S3_BUCKET_NAME, help="Target S3 Bucket")
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "ap-south-1"), help="AWS Region")
    args = parser.parse_args()

    if not args.bucket:
        print("\n[SKIP] S3 Manual Integration Test: No S3 bucket specified.")
        print("Please set URBAN_HEAT_S3_BUCKET or pass --bucket <name>.")
        sys.exit(0)

    try:
        mgr = get_aws_manager()
        print("Validating AWS credentials with STS...")
        identity = mgr.validate_credentials()
        print(f"Authenticated as: {identity['arn']} (Region: {identity['region']})")

        test_run_id = f"cli-test-{uuid.uuid4().hex[:6]}"
        adapter = S3StorageAdapter(
            bucket_name=args.bucket,
            region_name=args.region,
            prefix=f"urban-iq-manual-tests/{test_run_id}",
            aws_manager=mgr,
        )

        print(f"Running integration tests on s3://{args.bucket}/{adapter.prefix} ...")

        # Upload
        print("1. Uploading test dataset...")
        adapter.upload_json({"status": "OK", "id": test_run_id}, "test.json")
        adapter.upload_geojson(
            {"type": "FeatureCollection", "features": []},
            "test.geojson",
        )
        print("   Upload successful.")

        # Exists
        assert adapter.exists("test.json")
        print("2. Existence check verified.")

        # Download
        data = adapter.download_json("test.json")
        assert data["id"] == test_run_id
        print("3. Download and data integrity verified.")

        # Cleanup
        adapter.delete("test.json")
        adapter.delete("test.geojson")
        assert not adapter.exists("test.json")
        print("4. Cleanup verified.")

        print("\nAll live S3 integration checks PASSED successfully.")

    except Exception as err:
        print(f"\n[FAIL] Live S3 integration test failed: {err}")
        sys.exit(1)


if __name__ == "__main__":
    run_manual_cli()
