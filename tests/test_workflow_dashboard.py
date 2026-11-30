"""Unit and integration tests for Urban-IQ AWS Workflow Dashboard Integration.

Tests verify:
1. Retrieval of live dataset processing status (Dataset uploaded, Validation completed,
   Processing initiated, AI analysis running, Optimization completed, Results available).
2. S3-backed output references through secure backend APIs (LST, NDVI, NDBI, GeoJSON).
3. Processing timestamp and dataset metadata integrity.
4. Actual scientific heat predictions and intervention recommendations.
5. Secure storage download proxy endpoints for GeoJSON and GeoTIFF rasters.
6. Loading, empty and error handling for unknown cities.
7. Local development mode preservation without AWS credentials.
"""

import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from urban_heat.storage import get_storage_adapter


@pytest.fixture
def client():
    # Ensure fresh storage adapter in local mode
    get_storage_adapter(backend="LOCAL", refresh=True)
    return TestClient(app)


class TestWorkflowDatasetStatusAPI:
    """Test suite for /workflow/status/{city} and /workflow/dataset-status/{city}."""

    def test_workflow_status_pune_success(self, client):
        """Verify workflow status endpoint for Pune returns required fields and 7 statuses."""
        res = client.get("/workflow/status/pune")
        assert res.status_code == 200
        data = res.json()

        # 1. City and overall status
        assert data["city"] == "pune"
        assert data["current_status"] in [
            "Dataset uploaded",
            "Validation completed",
            "Processing initiated",
            "AI analysis running",
            "Optimization completed",
            "Results available",
            "Processing failed",
        ]
        assert data["storage_backend"] in ["S3", "LOCAL"]

        # 2. Check 6-step pipeline status progression
        statuses = data.get("statuses", [])
        status_names = [s["name"] for s in statuses]
        assert "Dataset uploaded" in status_names
        assert "Validation completed" in status_names
        assert "Processing initiated" in status_names
        assert "AI analysis running" in status_names
        assert "Optimization completed" in status_names
        assert "Results available" in status_names

        # 3. Check outputs dictionary
        outputs = data.get("outputs", {})
        assert "zones_geojson" in outputs
        assert "lst_raster" in outputs
        assert "ndvi_raster" in outputs
        assert "ndbi_raster" in outputs

        assert outputs["zones_geojson"]["format"] == "GeoJSON"
        assert outputs["lst_raster"]["format"] == "GeoTIFF"
        assert outputs["ndvi_raster"]["format"] == "GeoTIFF"
        assert outputs["ndbi_raster"]["format"] == "GeoTIFF"
        assert outputs["zones_geojson"]["exists"] is True

        # Ensure download URL points to secure backend proxy, not raw S3 credentials
        assert outputs["zones_geojson"]["download_url"].startswith("/storage/download?")
        assert outputs["lst_raster"]["download_url"].startswith("/storage/download?")

        # 4. Check dataset metadata
        meta = data.get("dataset_metadata", {})
        assert meta["city"] == "Pune"
        assert "sensor" in meta
        assert "acquisition_date" in meta
        assert "crs" in meta
        assert meta["zones_count"] == 31
        assert "last_processed_at" in meta

        # 5. Check real predictions
        preds = data.get("predictions", {})
        assert preds["total_zones"] == 31
        assert preds["mean_lst_c"] > 20.0
        assert preds["max_lst_c"] >= preds["mean_lst_c"]
        assert "hottest_zone" in preds
        assert "zone_id" in preds["hottest_zone"]

        # 6. Check real intervention recommendations
        recs = data.get("recommendations", {})
        assert recs["target_canopy_increase_pct"] > 0
        assert recs["cool_roof_target_pct"] > 0
        assert recs["projected_cooling_deg_c"] > 0
        assert len(recs["priority_wards"]) > 0

    def test_workflow_status_alias_endpoint(self, client):
        """Verify /workflow/dataset-status/{city} functions identically to /workflow/status/{city}."""
        res1 = client.get("/workflow/status/mumbai")
        res2 = client.get("/workflow/dataset-status/mumbai")
        assert res1.status_code == res2.status_code
        assert res1.json()["city"] == res2.json()["city"]
        assert res1.json()["predictions"]["total_zones"] == 43

    def test_workflow_status_unknown_city_returns_404(self, client):
        """Verify non-existent city returns 404 with structured 'Processing failed' status."""
        res = client.get("/workflow/status/nonexistent_metropolis")
        assert res.status_code == 404
        data = res.json()
        assert data["current_status"] == "Processing failed"
        assert "error" in data


class TestWorkflowTriggerAPI:
    """Test suite for triggering workflow execution."""

    def test_trigger_workflow_success(self, client):
        """Verify workflow trigger initiates processing and returns execution id."""
        res = client.post("/workflow/trigger/pune")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "PROCESSING_INITIATED"
        assert "execution_id" in data
        assert data["city"] == "pune"
        assert "workflow_type" in data


class TestSecureStorageDownloadAPI:
    """Test suite for secure backend proxy downloads (GeoJSON and GeoTIFF rasters)."""

    def test_download_zones_geojson_pune(self, client):
        """Verify downloading zones GeoJSON via secure backend proxy."""
        res = client.get("/storage/download?city=pune&file=zones_geojson")
        assert res.status_code == 200
        assert "application/geo+json" in res.headers.get("content-type", "")
        body = json.loads(res.content)
        assert body["type"] == "FeatureCollection"
        assert len(body["features"]) == 31

    def test_download_lst_raster_pune(self, client):
        """Verify downloading LST GeoTIFF raster via secure backend proxy."""
        res = client.get("/storage/download?city=pune&file=lst_raster")
        assert res.status_code == 200
        assert "image/tiff" in res.headers.get("content-type", "")
        # GeoTIFF files begin with standard TIFF magic bytes (II*\0 or MM\0*)
        assert res.content[:2] in [b"II", b"MM"]
        assert len(res.content) > 1000

    def test_download_ndvi_raster_pune(self, client):
        """Verify downloading NDVI GeoTIFF raster."""
        res = client.get("/storage/download?city=pune&file=ndvi_raster")
        assert res.status_code == 200
        assert "image/tiff" in res.headers.get("content-type", "")
        assert res.content[:2] in [b"II", b"MM"]

    def test_download_invalid_file_rejected(self, client):
        """Verify invalid or unauthorized file identifier is rejected with HTTP 400."""
        res = client.get("/storage/download?city=pune&file=unauthorized_secret.pem")
        assert res.status_code == 400
        assert "Invalid file identifier" in res.json()["detail"]
