"""
Unit tests for Urban-IQ storage adapters (LocalStorageAdapter and S3StorageAdapter).
Tests:
- Default configuration and dynamic switching (LOCAL vs S3)
- LocalStorageAdapter CRUD operations and path safety
- S3StorageAdapter mocked operations (upload, download, list, exists, delete)
- Coordinate reference system (CRS) and raster metadata preservation
- Strict privacy: Verification that no S3 objects or buckets are made public
- Error translation (NoSuchBucket, NoSuchKey, AccessDenied, ExpiredToken)
- Synchronization utility for city datasets
- FastAPI /storage/status diagnostic endpoint
"""

import io
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import botocore.exceptions
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from urban_heat.aws import (
    AWSConfigurationError,
    AWSCredentialsExpiredError,
    AWSMissingPermissionsError,
    AWSManager,
)
from urban_heat.storage import (
    DEFAULT_S3_PREFIX,
    DEFAULT_STORAGE_BACKEND,
    LocalStorageAdapter,
    S3StorageAdapter,
    StorageConfig,
    get_storage_adapter,
    sync_datasets_to_s3,
)


# ============================================================================
# 1. Configuration & Storage Switching Tests
# ============================================================================

def test_storage_config_defaults(monkeypatch):
    """Verify default storage configuration uses LOCAL backend and default region."""
    monkeypatch.delenv("URBAN_HEAT_STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("URBAN_HEAT_S3_BUCKET", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)

    cfg = StorageConfig.from_env()
    assert cfg.backend == DEFAULT_STORAGE_BACKEND
    assert cfg.bucket_name is None
    assert cfg.prefix == DEFAULT_S3_PREFIX


def test_storage_config_switching(monkeypatch):
    """Verify switching to S3 via environment variables."""
    monkeypatch.setenv("URBAN_HEAT_STORAGE_BACKEND", "S3")
    monkeypatch.setenv("URBAN_HEAT_S3_BUCKET", "test-urban-iq-bucket")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("URBAN_HEAT_S3_PREFIX", "custom-prefix")

    cfg = StorageConfig.from_env()
    assert cfg.backend == "S3"
    assert cfg.bucket_name == "test-urban-iq-bucket"
    assert cfg.region_name == "ap-south-1"
    assert cfg.prefix == "custom-prefix"


def test_get_storage_adapter_factory(monkeypatch):
    """Verify factory returns appropriate adapter based on configuration."""
    # 1. Local adapter
    monkeypatch.setenv("URBAN_HEAT_STORAGE_BACKEND", "LOCAL")
    adapter = get_storage_adapter(refresh=True)
    assert isinstance(adapter, LocalStorageAdapter)

    # 2. S3 adapter with bucket
    monkeypatch.setenv("URBAN_HEAT_STORAGE_BACKEND", "S3")
    monkeypatch.setenv("URBAN_HEAT_S3_BUCKET", "test-bucket")
    adapter_s3 = get_storage_adapter(refresh=True)
    assert isinstance(adapter_s3, S3StorageAdapter)
    assert adapter_s3.bucket_name == "test-bucket"

    # 3. S3 adapter requested but no bucket -> falls back safely to Local
    monkeypatch.delenv("URBAN_HEAT_S3_BUCKET", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    adapter_fallback = get_storage_adapter(backend="S3", refresh=True)
    assert isinstance(adapter_fallback, LocalStorageAdapter)


# ============================================================================
# 2. LocalStorageAdapter Functionality Tests
# ============================================================================

def test_local_storage_crud_operations():
    """Verify LocalStorageAdapter upload, download, list, exists, and delete."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        adapter = LocalStorageAdapter(root_dir=tmp_dir)

        # Upload bytes
        test_data = b"Urban-IQ Satellite Test"
        path = adapter.upload_bytes(test_data, "test/data.bin")
        assert Path(path).exists()
        assert adapter.exists("test/data.bin")

        # Download bytes
        retrieved = adapter.download_bytes("test/data.bin")
        assert retrieved == test_data

        # Upload and download JSON
        json_obj = {"city": "Pune", "lst_avg": 33.5, "status": "nominal"}
        adapter.upload_json(json_obj, "test/info.json")
        retrieved_json = adapter.download_json("test/info.json")
        assert retrieved_json == json_obj

        # Upload and download GeoJSON
        geojson_obj = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"zone_id": "PUN-01", "ndvi": 0.45},
                "geometry": {"type": "Point", "coordinates": [73.85, 18.52]},
            }],
        }
        adapter.upload_geojson(geojson_obj, "test/zones.geojson")
        retrieved_geojson = adapter.download_geojson("test/zones.geojson")
        assert retrieved_geojson["type"] == "FeatureCollection"
        assert len(retrieved_geojson["features"]) == 1

        # List objects
        items = adapter.list_objects("test")
        keys = [item["key"] for item in items]
        assert any("data.bin" in k for k in keys)
        assert any("info.json" in k for k in keys)
        assert any("zones.geojson" in k for k in keys)

        # Delete
        assert adapter.delete("test/data.bin")
        assert not adapter.exists("test/data.bin")


def test_local_storage_raster_preserves_crs():
    """Verify raster upload and download preserves array values and CRS metadata."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        adapter = LocalStorageAdapter(root_dir=tmp_dir)

        arr = np.array([[31.5, 32.0], [33.2, 34.0]], dtype=np.float32)
        meta = {
            "crs": "EPSG:32643",
            "transform": [10.0, 0.0, 380000.0, 0.0, -10.0, 2050000.0],
            "nodata": -9999.0,
            "band_name": "LST_Celsius",
        }

        adapter.upload_raster(arr, "rasters/lst.tif", meta=meta)
        assert adapter.exists("rasters/lst.tif")

        loaded_arr, loaded_meta = adapter.download_raster("rasters/lst.tif")
        np.testing.assert_allclose(loaded_arr, arr)
        assert str(loaded_meta.get("crs")) == "EPSG:32643"
        assert loaded_meta.get("nodata") == -9999.0


# ============================================================================
# 3. S3StorageAdapter Mocked Operations Tests
# ============================================================================

def test_s3_storage_upload_bytes_privacy():
    """Verify S3 upload enforces ServerSideEncryption AES256 and private ACL."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(
        bucket_name="urban-iq-secure-bucket",
        region_name="ap-south-1",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    test_data = b"S3 Payload Data"
    res = adapter.upload_bytes(test_data, "satellite/l9_lst.bin")
    assert res == "s3://urban-iq-secure-bucket/urban-iq/satellite/l9_lst.bin"

    mock_s3.put_object.assert_called_once()
    kwargs = mock_s3.put_object.call_args[1]
    assert kwargs["Bucket"] == "urban-iq-secure-bucket"
    assert kwargs["Key"] == "urban-iq/satellite/l9_lst.bin"
    assert kwargs["Body"] == test_data
    # Security requirement: Strictly private and encrypted
    assert kwargs["ACL"] == "private"
    assert kwargs["ServerSideEncryption"] == "AES256"


def test_s3_storage_download_bytes():
    """Verify S3 download_bytes reads from body stream."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    mock_body = MagicMock()
    mock_body.read.return_value = b"Satellite GeoTIFF Stream"
    mock_s3.get_object.return_value = {"Body": mock_body}

    adapter = S3StorageAdapter(
        bucket_name="test-bucket",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    data = adapter.download_bytes("rasters/sentinel2_ndvi.tif")
    assert data == b"Satellite GeoTIFF Stream"
    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="urban-iq/rasters/sentinel2_ndvi.tif",
    )


def test_s3_storage_upload_geojson_and_json():
    """Verify GeoJSON and JSON uploads with appropriate content type."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(
        bucket_name="test-bucket",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    geojson_data = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"zone_id": "PUN-01"}}],
    }

    adapter.upload_geojson(geojson_data, "cities/pune/zones.geojson")
    put_args = mock_s3.put_object.call_args[1]
    assert put_args["ContentType"] == "application/geo+json"
    assert put_args["ACL"] == "private"

    # Download verification
    mock_body = MagicMock()
    mock_body.read.return_value = json.dumps(geojson_data).encode("utf-8")
    mock_s3.get_object.return_value = {"Body": mock_body}

    retrieved = adapter.download_geojson("cities/pune/zones.geojson")
    assert retrieved["type"] == "FeatureCollection"
    assert retrieved["features"][0]["properties"]["zone_id"] == "PUN-01"


def test_s3_storage_raster_preserves_crs_and_metadata():
    """Verify raster upload to S3 serializes CRS and transform into S3 metadata headers."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(
        bucket_name="test-bucket",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    arr = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
    meta = {
        "crs": "EPSG:4326",
        "transform": [0.001, 0.0, 73.8, 0.0, -0.001, 18.5],
        "nodata": -9999.0,
    }

    adapter.upload_raster(arr, "rasters/ndvi.tif", meta=meta)

    # First call uploaded the metadata JSON sidecar, second uploaded the raster bytes
    assert mock_s3.put_object.call_count == 2
    raster_call_args = mock_s3.put_object.call_args_list[1][1]
    s3_meta = raster_call_args.get("Metadata", {})
    assert s3_meta.get("crs") == "EPSG:4326"
    assert "transform" in s3_meta
    assert raster_call_args.get("ACL") == "private"


def test_s3_storage_list_objects():
    """Verify list_objects utilizes pagination and filters companion metadata."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    mock_paginator = MagicMock()
    mock_s3.get_paginator.return_value = mock_paginator
    mock_paginator.paginate.return_value = [
        {
            "Contents": [
                {
                    "Key": "urban-iq/cities/pune/pune_zones.geojson",
                    "Size": 34500,
                    "LastModified": "2026-11-29T12:00:00Z",
                    "ETag": '"abc123etag"',
                },
                {
                    "Key": "urban-iq/cities/pune/pune_zones.geojson.meta.json",
                    "Size": 250,
                    "LastModified": "2026-11-29T12:00:00Z",
                },
            ]
        }
    ]

    adapter = S3StorageAdapter(bucket_name="test-bucket", aws_manager=mock_mgr)
    items = adapter.list_objects("cities/pune")

    assert len(items) == 1
    assert items[0]["key"] == "urban-iq/cities/pune/pune_zones.geojson"
    assert items[0]["size"] == 34500


def test_s3_storage_exists_and_delete():
    """Verify exists and delete methods against S3 client."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(bucket_name="test-bucket", aws_manager=mock_mgr)

    # Exists check
    mock_s3.head_object.return_value = {"ContentLength": 1024}
    assert adapter.exists("data/file.geojson") is True

    # Missing check
    mock_s3.head_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject"
    )
    assert adapter.exists("data/missing.geojson") is False

    # Delete
    mock_s3.delete_object.return_value = {}
    assert adapter.delete("data/file.geojson") is True


def test_s3_storage_error_translations():
    """Verify clear error translations for S3 failure scenarios."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(bucket_name="non-existent-bucket", aws_manager=mock_mgr)

    # 1. NoSuchBucket -> AWSConfigurationError
    mock_s3.put_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "NoSuchBucket", "Message": "The specified bucket does not exist"}},
        "PutObject",
    )
    with pytest.raises(AWSConfigurationError) as exc_info:
        adapter.upload_bytes(b"data", "test.bin")
    assert "Target S3 bucket 'non-existent-bucket' does not exist" in str(exc_info.value)

    # 2. AccessDenied -> AWSMissingPermissionsError
    mock_s3.put_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}}, "PutObject"
    )
    with pytest.raises(AWSMissingPermissionsError) as exc_info:
        adapter.upload_bytes(b"data", "test.bin")
    assert "Access Denied on s3://" in str(exc_info.value)

    # 3. ExpiredToken -> AWSCredentialsExpiredError
    mock_s3.put_object.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "ExpiredToken", "Message": "The security token is expired"}}, "PutObject"
    )
    with pytest.raises(AWSCredentialsExpiredError) as exc_info:
        adapter.upload_bytes(b"data", "test.bin")
    assert "expired" in str(exc_info.value).lower()


# ============================================================================
# 4. Dataset Synchronization & Scientific Preservation Tests
# ============================================================================

def test_sync_datasets_dry_run_discovers_cities():
    """Verify sync_datasets_to_s3 discovers actual city datasets without mutating data."""
    mock_mgr = MagicMock(spec=AWSManager)
    adapter = S3StorageAdapter(
        bucket_name="preview-bucket",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    result = sync_datasets_to_s3(city_name="pune", s3_adapter=adapter, dry_run=True)
    assert result["dry_run"] is True
    assert result["total_files"] >= 3  # pune_zones.geojson, model joblib, model json
    keys = [item["s3_key"] for item in result["uploaded"]]
    assert any("pune_zones.geojson" in k for k in keys)


def test_scientific_measurements_unmodified():
    """Verify that serialization preserves floating point values for LST and NDVI without modification."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        adapter = LocalStorageAdapter(root_dir=tmp_dir)

        # Precise biophysical measurements
        raw_geojson = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {
                    "zone_id": "PUN-01",
                    "lst": 33.42158912,
                    "ndvi": 0.31298451,
                    "ndbi": -0.12458921,
                },
                "geometry": {"type": "Point", "coordinates": [73.8567, 18.5204]},
            }],
        }

        adapter.upload_geojson(raw_geojson, "test/pune_exact.geojson")
        loaded = adapter.download_geojson("test/pune_exact.geojson")

        prop_orig = raw_geojson["features"][0]["properties"]
        prop_loaded = loaded["features"][0]["properties"]

        assert np.isclose(prop_orig["lst"], prop_loaded["lst"], rtol=1e-7)
        assert np.isclose(prop_orig["ndvi"], prop_loaded["ndvi"], rtol=1e-7)
        assert np.isclose(prop_orig["ndbi"], prop_loaded["ndbi"], rtol=1e-7)


# ============================================================================
# 5. FastAPI /storage/status Integration Endpoint Test
# ============================================================================

def test_fastapi_storage_status_endpoint():
    """Verify GET /storage/status returns current backend metadata."""
    client = TestClient(app)
    response = client.get("/storage/status")
    assert response.status_code == 200
    data = response.json()
    assert "backend" in data
    assert data["backend"] in ("LOCAL", "S3")
    assert "local_root" in data


# ============================================================================
# 6. S3 File Transfer & Metadata Verification Tests
# ============================================================================

def test_s3_storage_upload_and_download_file(tmp_path):
    """Verify S3 upload_file and download_file preserve file paths, private ACL, and encryption."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(
        bucket_name="urban-iq-data-bucket",
        prefix="urban-iq",
        aws_manager=mock_mgr,
    )

    # 1. Test upload_file
    sample_file = tmp_path / "landsat_pune_b10.tif"
    sample_file.write_bytes(b"TIFF_DUMMY_BYTES_12345")

    res = adapter.upload_file(
        local_path=sample_file,
        remote_key="cities/pune/raw/landsat_pune_b10.tif",
        metadata={"city": "pune", "band": "lwir11"},
    )
    assert res == "s3://urban-iq-data-bucket/urban-iq/cities/pune/raw/landsat_pune_b10.tif"

    mock_s3.upload_file.assert_called_once()
    call_args = mock_s3.upload_file.call_args[1]
    assert call_args["Bucket"] == "urban-iq-data-bucket"
    assert call_args["Key"] == "urban-iq/cities/pune/raw/landsat_pune_b10.tif"
    assert call_args["ExtraArgs"]["ACL"] == "private"
    assert call_args["ExtraArgs"]["ServerSideEncryption"] == "AES256"
    assert call_args["ExtraArgs"]["Metadata"]["city"] == "pune"

    # 2. Test download_file
    target_dest = tmp_path / "downloads" / "restored.tif"
    result_path = adapter.download_file(
        remote_key="cities/pune/raw/landsat_pune_b10.tif",
        target_local_path=target_dest,
    )
    assert result_path == target_dest
    mock_s3.download_file.assert_called_once_with(
        Bucket="urban-iq-data-bucket",
        Key="urban-iq/cities/pune/raw/landsat_pune_b10.tif",
        Filename=str(target_dest.resolve()),
    )


def test_s3_storage_get_metadata():
    """Verify S3 get_metadata retrieves size, content_type, and user metadata."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    mock_s3.head_object.return_value = {
        "ContentLength": 54321,
        "ContentType": "application/geo+json",
        "LastModified": now,
        "Metadata": {"city": "delhi", "zones": "150"},
        "ServerSideEncryption": "AES256",
    }

    adapter = S3StorageAdapter(bucket_name="meta-bucket", prefix="urban-iq", aws_manager=mock_mgr)
    meta = adapter.get_metadata("cities/delhi/zones.geojson")

    assert meta["size"] == 54321
    assert meta["content_type"] == "application/geo+json"
    assert meta["last_modified"] == now
    assert meta["Metadata"]["city"] == "delhi"
    assert meta["server_side_encryption"] == "AES256"


def test_s3_storage_pipeline_process_city_integration(monkeypatch, tmp_path):
    """Verify process_city uses the S3 storage adapter to store GeoJSON and rasters (LST, NDVI, NDBI)."""
    from urban_heat.process import process_city
    from urban_heat.config import load_city_config
    import geopandas as gpd
    from shapely.geometry import Polygon

    mock_adapter = MagicMock(spec=S3StorageAdapter)
    mock_adapter.upload_file.return_value = "s3://bucket/test/zones.geojson"
    mock_adapter.upload_raster.return_value = "s3://bucket/test/raster.tif"

    dummy_config = load_city_config("pune")

    with patch("urban_heat.process.city_data_dir") as mock_city_dir, \
         patch("urban_heat.process.compute_lst") as mock_compute_lst, \
         patch("urban_heat.process.create_sentinel2_cloud_mask") as mock_cloud, \
         patch("urban_heat.process.compute_ndvi") as mock_ndvi, \
         patch("urban_heat.process.compute_ndbi") as mock_ndbi, \
         patch("urban_heat.boundary.load_boundary") as mock_bound, \
         patch("urban_heat.process.create_grid") as mock_grid, \
         patch("urban_heat.process.aggregate_raster_to_zones") as mock_agg, \
         patch("urban_heat.process.processed_dir") as mock_proc_dir, \
         patch("urban_heat.process._print_processing_summary"):

        city_dir = tmp_path / "pune"
        city_dir.mkdir(parents=True)
        meta_file = city_dir / "acquisition_metadata.json"
        
        b10 = city_dir / "b10.tif"
        qa = city_dir / "qa.tif"
        b04 = city_dir / "b04.tif"
        b08 = city_dir / "b08.tif"
        b11 = city_dir / "b11.tif"
        scl = city_dir / "scl.tif"
        for p in [b10, qa, b04, b08, b11, scl]:
            p.write_bytes(b"dummy")

        meta_data = {
            "landsat": {"files": {"lwir11": str(b10), "qa_pixel": str(qa)}},
            "sentinel2": {"files": {"B04": str(b04), "B08": str(b08), "B11": str(b11), "SCL": str(scl)}},
        }
        meta_file.write_text(json.dumps(meta_data))
        mock_city_dir.return_value = city_dir

        out_dir = tmp_path / "processed" / "pune"
        out_dir.mkdir(parents=True)
        mock_proc_dir.return_value = out_dir

        dummy_arr = np.array([[30.0, 31.0], [32.0, 33.0]], dtype=np.float32)
        dummy_meta = {"crs": "EPSG:32643", "transform": [10.0, 0, 0, 0, -10.0, 0]}
        mock_compute_lst.return_value = (dummy_arr, dummy_meta)
        mock_cloud.return_value = (np.ones((2, 2), dtype=bool), dummy_meta)
        mock_ndvi.return_value = (dummy_arr, dummy_meta)
        mock_ndbi.return_value = (dummy_arr, dummy_meta)

        poly = Polygon([(73.8, 18.5), (73.9, 18.5), (73.9, 18.6), (73.8, 18.6)])
        gdf_dummy = gpd.GeoDataFrame({"geometry": [poly], "zone_id": ["Z1"]}, crs="EPSG:4326")
        mock_bound.return_value = gdf_dummy
        mock_grid.return_value = gdf_dummy.copy()
        mock_agg.return_value = pd.Series([32.0], index=[0])

        out_path = process_city(dummy_config, storage_adapter=mock_adapter, save_rasters=True)
        assert out_path.exists()

        assert mock_adapter.upload_file.call_count >= 1
        geojson_call = mock_adapter.upload_file.call_args_list[0]
        assert "pune_zones.geojson" in str(geojson_call[0][0])
        assert "pune/processed/pune_zones.geojson" in geojson_call[0][1]

        assert mock_adapter.upload_raster.call_count == 3
        raster_keys = [call[0][1] for call in mock_adapter.upload_raster.call_args_list]
        assert any("pune_lst.tif" in k for k in raster_keys)
        assert any("pune_ndvi.tif" in k for k in raster_keys)
        assert any("pune_ndbi.tif" in k for k in raster_keys)


def test_s3_storage_pipeline_acquire_integration(tmp_path):
    """Verify acquire module can upload scenes and metadata to S3 adapter."""
    from urban_heat.acquire import download_landsat_scene, print_acquisition_summary, SceneResult
    from urban_heat.config import load_city_config
    import geopandas as gpd
    from shapely.geometry import Polygon

    mock_adapter = MagicMock(spec=S3StorageAdapter)
    mock_adapter.upload_file.return_value = "s3://bucket/test/raw.tif"

    dummy_config = load_city_config("pune")
    poly = Polygon([(73.8, 18.5), (73.9, 18.5), (73.9, 18.6), (73.8, 18.6)])
    boundary_gdf = gpd.GeoDataFrame({"geometry": [poly]}, crs="EPSG:4326")

    l_scene = SceneResult(
        collection="landsat-c2-l2",
        scene_id="LC09_MOCK_SCENE_NEW",
        datetime="2026-05-01T05:30:00Z",
        cloud_cover=2.5,
        platform="LANDSAT_9",
        asset_hrefs={"lwir11": "https://example.com/b10.tif"},
    )
    s_scene = SceneResult(
        collection="sentinel-2-l2a",
        scene_id="S2A_MOCK_SCENE_NEW",
        datetime="2026-05-01T05:30:00Z",
        cloud_cover=1.2,
        platform="Sentinel-2A",
        asset_hrefs={"B04": "https://example.com/b04.tif"},
    )

    with patch("urban_heat.acquire.download_and_clip_band") as mock_clip, \
         patch("urban_heat.acquire.raw_dir") as mock_raw_dir:
        raw_out = tmp_path / "raw" / "landsat"
        raw_out.mkdir(parents=True, exist_ok=True)
        mock_raw_dir.return_value = raw_out

        test_file = raw_out / "LC09_MOCK_SCENE_NEW_lwir11.tif"
        test_file.write_bytes(b"clipped_band")
        mock_clip.return_value = test_file

        paths = download_landsat_scene(
            l_scene,
            boundary_gdf,
            dummy_config,
            storage_adapter=mock_adapter,
        )
        assert "lwir11" in paths
        mock_adapter.upload_file.assert_called_with(test_file, "pune/raw/landsat/LC09_MOCK_SCENE_NEW_lwir11.tif")

    print_acquisition_summary(
        l_scene,
        s_scene,
        landsat_paths={"lwir11": test_file},
        sentinel2_paths={"B04": test_file},
        storage_adapter=mock_adapter,
    )
    meta_upload_calls = [
        call for call in mock_adapter.upload_file.call_args_list
        if "acquisition_metadata.json" in str(call)
    ]
    assert len(meta_upload_calls) >= 1


def test_s3_all_operations_strictly_private():
    """Verify that all S3 operations enforce private ACL and server-side encryption AES256."""
    mock_mgr = MagicMock(spec=AWSManager)
    mock_s3 = MagicMock()
    mock_mgr.get_client.return_value = mock_s3

    adapter = S3StorageAdapter(bucket_name="private-audit-bucket", aws_manager=mock_mgr)

    # 1. upload_bytes
    adapter.upload_bytes(b"data", "test.bin")
    put_call = mock_s3.put_object.call_args[1]
    assert put_call["ACL"] == "private"
    assert put_call["ServerSideEncryption"] == "AES256"

    # 2. upload_json
    adapter.upload_json({"test": True}, "test.json")
    put_call_json = mock_s3.put_object.call_args[1]
    assert put_call_json["ACL"] == "private"
    assert put_call_json["ServerSideEncryption"] == "AES256"

    # 3. upload_geojson
    adapter.upload_geojson({"type": "FeatureCollection", "features": []}, "test.geojson")
    put_call_geojson = mock_s3.put_object.call_args[1]
    assert put_call_geojson["ACL"] == "private"
    assert put_call_geojson["ServerSideEncryption"] == "AES256"


class _DummyMLModel:
    def predict(self, X):
        return np.array([32.5] * len(X))


def test_backend_s3_download_on_missing_local_file(monkeypatch, tmp_path):
    """Verify backend get_city_data downloads from S3 when local dataset is missing."""
    from backend.main import get_city_data, _CITY_CACHE

    if "s3city" in _CITY_CACHE:
        del _CITY_CACHE._cache["s3city"]

    mock_s3_adapter = MagicMock(spec=S3StorageAdapter)
    mock_s3_adapter.exists.return_value = True

    fake_geojson = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"zone_id": "S3-1", "lst": 32.5, "ndvi": 0.4, "ndbi": -0.1, "uhi_intensity": 2.1},
            "geometry": {"type": "Polygon", "coordinates": [[[73.8, 18.5], [73.9, 18.5], [73.9, 18.6], [73.8, 18.6], [73.8, 18.5]]]},
        }],
    }

    def fake_download_file(remote_key, target_local_path):
        target = Path(target_local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if "zones.geojson" in remote_key:
            target.write_text(json.dumps(fake_geojson), encoding="utf-8")
        elif "model" in remote_key:
            import joblib
            joblib.dump(_DummyMLModel(), target)

    mock_s3_adapter.download_file.side_effect = fake_download_file

    with patch("urban_heat.storage.get_storage_adapter", return_value=mock_s3_adapter), \
         patch("backend.main.get_storage_adapter", return_value=mock_s3_adapter), \
         patch("backend.main.processed_dir") as mock_proc:

        proc_dir = tmp_path / "processed" / "s3city"
        mock_proc.return_value = proc_dir

        gdf, raw_json, model = get_city_data("s3city")
        assert raw_json["type"] == "FeatureCollection"
        assert len(raw_json["features"]) == 1
        assert raw_json["features"][0]["properties"]["zone_id"] == "S3-1"
