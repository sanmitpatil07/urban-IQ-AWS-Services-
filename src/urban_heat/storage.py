"""
Storage Adapter Architecture for Urban-IQ.

Provides a unified interface for satellite dataset storage supporting:
- Local filesystem storage (default, fully preserving existing local functionality)
- Amazon S3 cloud storage using Boto3
- Dynamic switching between LOCAL and S3 via URBAN_HEAT_STORAGE_BACKEND configuration
- Upload, download, listing, existence-check, and metadata operations
- Storing LST, NDVI, NDBI, GeoTIFF, GeoJSON, Joblib models, and metadata
- Preservation of Coordinate Reference Systems (CRS) and raster metadata (transform, nodata, shape)
- Strict security: Never sets public ACLs or policies (all uploads remain private)
- Robust error handling, retries, and structured logging
- Automatic sync utilities for uploading existing city satellite datasets to S3
"""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from urban_heat.aws import (
    AWSAuthenticationError,
    AWSConfig,
    AWSConfigurationError,
    AWSCredentialsExpiredError,
    AWSCredentialsMissingError,
    AWSManager,
    AWSMissingPermissionsError,
    get_aws_manager,
)
from urban_heat.utils import DATA_DIR, log

logger = logging.getLogger("urban_heat.storage")

# Try to import rasterio for native GeoTIFF reading/writing if available
try:
    import rasterio
    from rasterio.io import MemoryFile
    RASTERIO_AVAILABLE = True
except Exception:
    rasterio = None
    MemoryFile = None
    RASTERIO_AVAILABLE = False


# ============================================================================
# Storage Configuration
# ============================================================================

DEFAULT_STORAGE_BACKEND = "LOCAL"  # Options: "LOCAL", "S3"
DEFAULT_S3_PREFIX = "urban-iq"


@dataclass
class StorageConfig:
    """Configuration container for dataset storage backend."""
    backend: str = field(
        default_factory=lambda: (
            os.getenv("URBAN_HEAT_STORAGE_BACKEND")
            or os.getenv("STORAGE_BACKEND")
            or DEFAULT_STORAGE_BACKEND
        ).upper()
    )
    bucket_name: Optional[str] = field(
        default_factory=lambda: (
            os.getenv("URBAN_HEAT_S3_BUCKET")
            or os.getenv("AWS_S3_BUCKET")
            or None
        )
    )
    region_name: str = field(
        default_factory=lambda: (
            os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or "ap-south-1"
        )
    )
    prefix: str = field(
        default_factory=lambda: (
            os.getenv("URBAN_HEAT_S3_PREFIX") or DEFAULT_S3_PREFIX
        ).strip("/")
    )
    local_root: Path = field(
        default_factory=lambda: Path(
            os.getenv("URBAN_HEAT_DATA_DIR", DATA_DIR)
        ).resolve()
    )
    server_side_encryption: str = "AES256"

    @classmethod
    def from_env(cls, **overrides) -> "StorageConfig":
        """Factory method loading storage configuration from environment."""
        cfg = cls()
        for k, v in overrides.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
        cfg.backend = cfg.backend.upper()
        return cfg


# ============================================================================
# Storage Adapter Base Interface
# ============================================================================

class StorageAdapter(ABC):
    """Abstract Base Class defining the storage adapter contract."""

    @abstractmethod
    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """Upload a local file to storage. Returns the target identifier or key."""
        pass

    @abstractmethod
    def download_file(
        self,
        remote_key: str,
        target_local_path: Union[str, Path],
    ) -> Path:
        """Download an object from storage to a local file path."""
        pass

    @abstractmethod
    def upload_bytes(
        self,
        data: bytes,
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """Upload in-memory bytes to storage."""
        pass

    @abstractmethod
    def download_bytes(self, remote_key: str) -> bytes:
        """Download object content as in-memory bytes."""
        pass

    @abstractmethod
    def upload_json(
        self,
        data: Union[dict, list],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """Upload a Python dictionary or list as JSON."""
        pass

    @abstractmethod
    def download_json(self, remote_key: str) -> Union[dict, list]:
        """Download and parse a JSON object from storage."""
        pass

    @abstractmethod
    def upload_geojson(
        self,
        geojson_data: Union[dict, str],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        """Upload GeoJSON data with appropriate geospatial metadata."""
        pass

    @abstractmethod
    def download_geojson(self, remote_key: str) -> dict:
        """Download and parse GeoJSON from storage."""
        pass

    @abstractmethod
    def upload_raster(
        self,
        data: np.ndarray,
        remote_key: str,
        meta: Dict[str, Any],
    ) -> str:
        """
        Upload raster band array (LST, NDVI, NDBI) preserving CRS and transform metadata.
        """
        pass

    @abstractmethod
    def download_raster(self, remote_key: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Download raster array and its associated metadata (CRS, transform, nodata).
        """
        pass

    @abstractmethod
    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        """List objects matching a prefix."""
        pass

    @abstractmethod
    def exists(self, remote_key: str) -> bool:
        """Check whether an object exists in storage."""
        pass

    @abstractmethod
    def delete(self, remote_key: str) -> bool:
        """Delete an object from storage."""
        pass

    @abstractmethod
    def get_metadata(self, remote_key: str) -> Dict[str, Any]:
        """Retrieve metadata for an object."""
        pass


# ============================================================================
# Local Storage Adapter
# ============================================================================

class LocalStorageAdapter(StorageAdapter):
    """
    Local filesystem storage adapter.
    Preserves all existing local path structures and file formats.
    """

    def __init__(self, root_dir: Optional[Union[str, Path]] = None):
        self.root_dir = Path(root_dir or DATA_DIR).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("LocalStorageAdapter initialized at: %s", self.root_dir)

    def _resolve(self, key: str) -> Path:
        """Resolve a relative key to an absolute Path under root_dir."""
        clean_key = key.lstrip("/\\")
        target = (self.root_dir / clean_key).resolve()
        # Security check: prevent directory traversal outside root_dir
        if not str(target).startswith(str(self.root_dir)):
            raise ValueError(f"Path traversal detected: {key} resolves outside {self.root_dir}")
        return target

    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        source = Path(local_path).resolve()
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        dest = self._resolve(remote_key)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # If source and dest are the same file, nothing to copy
        if source != dest:
            import shutil
            shutil.copy2(source, dest)

        if metadata:
            meta_path = dest.with_suffix(dest.suffix + ".meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

        logger.info("Local upload: %s -> %s", source.name, dest)
        return str(dest)

    def download_file(
        self,
        remote_key: str,
        target_local_path: Union[str, Path],
    ) -> Path:
        src = self._resolve(remote_key)
        if not src.exists():
            raise FileNotFoundError(f"Object not found in local storage: {remote_key}")

        dst = Path(target_local_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)

        if src != dst:
            import shutil
            shutil.copy2(src, dst)

        logger.info("Local download: %s -> %s", src, dst)
        return dst

    def upload_bytes(
        self,
        data: bytes,
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        dest = self._resolve(remote_key)
        dest.parent.mkdir(parents=True, exist_ok=True)

        with open(dest, "wb") as f:
            f.write(data)

        if metadata:
            meta_path = dest.with_suffix(dest.suffix + ".meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

        return str(dest)

    def download_bytes(self, remote_key: str) -> bytes:
        src = self._resolve(remote_key)
        if not src.exists():
            raise FileNotFoundError(f"Object not found in local storage: {remote_key}")
        with open(src, "rb") as f:
            return f.read()

    def upload_json(
        self,
        data: Union[dict, list],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        raw_bytes = json.dumps(data, indent=2).encode("utf-8")
        return self.upload_bytes(raw_bytes, remote_key, metadata=metadata, content_type="application/json")

    def download_json(self, remote_key: str) -> Union[dict, list]:
        raw_bytes = self.download_bytes(remote_key)
        return json.loads(raw_bytes.decode("utf-8"))

    def upload_geojson(
        self,
        geojson_data: Union[dict, str],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        if isinstance(geojson_data, str):
            raw_bytes = geojson_data.encode("utf-8")
        else:
            raw_bytes = json.dumps(geojson_data, indent=2).encode("utf-8")
        return self.upload_bytes(
            raw_bytes,
            remote_key,
            metadata=metadata,
            content_type="application/geo+json",
        )

    def download_geojson(self, remote_key: str) -> dict:
        data = self.download_json(remote_key)
        if not isinstance(data, dict):
            raise ValueError(f"Expected GeoJSON FeatureCollection dict, got {type(data)}")
        return data

    def upload_raster(
        self,
        data: np.ndarray,
        remote_key: str,
        meta: Dict[str, Any],
    ) -> str:
        dest = self._resolve(remote_key)
        dest.parent.mkdir(parents=True, exist_ok=True)

        clean_meta = _sanitize_raster_meta(meta, data)

        if RASTERIO_AVAILABLE:
            with rasterio.open(dest, "w", **clean_meta) as dst:
                if data.ndim == 2:
                    dst.write(data, 1)
                else:
                    dst.write(data)
        else:
            # Fallback for environments without compiled GDAL: save compressed numpy + companion metadata
            np.savez_compressed(dest.with_suffix(".npz"), data=data)
            with open(dest.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
                json.dump(_serialize_meta_for_json(clean_meta), f, indent=2)

        # Store metadata sidecar for uniform retrieval
        meta_sidecar = dest.with_suffix(".meta.json")
        with open(meta_sidecar, "w", encoding="utf-8") as f:
            json.dump(_serialize_meta_for_json(clean_meta), f, indent=2)

        return str(dest)

    def download_raster(self, remote_key: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        src = self._resolve(remote_key)
        if not src.exists() and not src.with_suffix(".npz").exists():
            raise FileNotFoundError(f"Raster not found: {remote_key}")

        # Check for sidecar metadata
        meta_sidecar = src.with_suffix(".meta.json")
        meta = {}
        if meta_sidecar.exists():
            with open(meta_sidecar, "r", encoding="utf-8") as f:
                meta = _deserialize_meta_from_json(json.load(f))

        if RASTERIO_AVAILABLE and src.exists():
            with rasterio.open(src) as src_r:
                data = src_r.read(1) if src_r.count == 1 else src_r.read()
                # Update with in-file rasterio metadata
                meta.update(src_r.meta)
                return data, meta

        # Fallback load from npz
        npz_file = src if src.suffix == ".npz" else src.with_suffix(".npz")
        if npz_file.exists():
            with np.load(npz_file) as loaded:
                data = loaded["data"]
            return data, meta

        raise FileNotFoundError(f"Cannot read raster format for {remote_key}")

    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        search_dir = self._resolve(prefix)
        if not search_dir.exists():
            return []

        results = []
        if search_dir.is_file():
            rel_key = str(search_dir.relative_to(self.root_dir)).replace("\\", "/")
            stat = search_dir.stat()
            results.append({
                "key": rel_key,
                "size": stat.st_size,
                "last_modified": stat.st_mtime,
            })
            return results

        for p in search_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".meta.json"):
                rel_key = str(p.relative_to(self.root_dir)).replace("\\", "/")
                stat = p.stat()
                results.append({
                    "key": rel_key,
                    "size": stat.st_size,
                    "last_modified": stat.st_mtime,
                })
        return results

    def exists(self, remote_key: str) -> bool:
        try:
            p = self._resolve(remote_key)
            return p.exists() or p.with_suffix(".npz").exists()
        except Exception:
            return False

    def delete(self, remote_key: str) -> bool:
        src = self._resolve(remote_key)
        deleted = False
        if src.exists():
            src.unlink()
            deleted = True
        npz_file = src.with_suffix(".npz")
        if npz_file.exists():
            npz_file.unlink()
            deleted = True
        meta_file = src.with_suffix(".meta.json")
        if meta_file.exists():
            meta_file.unlink()
            deleted = True
        return deleted

    def get_metadata(self, remote_key: str) -> Dict[str, Any]:
        src = self._resolve(remote_key)
        meta_sidecar = src.with_suffix(".meta.json")
        if meta_sidecar.exists():
            with open(meta_sidecar, "r", encoding="utf-8") as f:
                return json.load(f)
        if src.exists():
            stat = src.stat()
            return {"size": stat.st_size, "last_modified": stat.st_mtime}
        raise FileNotFoundError(f"Object not found: {remote_key}")


# ============================================================================
# S3 Storage Adapter
# ============================================================================

class S3StorageAdapter(StorageAdapter):
    """
    Amazon S3 Storage Adapter using Boto3.
    Ensures strict privacy (never makes buckets or objects public) and preserves metadata.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        region_name: Optional[str] = None,
        prefix: Optional[str] = None,
        aws_manager: Optional[AWSManager] = None,
    ):
        self.bucket_name = (
            bucket_name
            or os.getenv("URBAN_HEAT_S3_BUCKET")
            or os.getenv("AWS_S3_BUCKET")
        )
        if not self.bucket_name:
            raise AWSConfigurationError(
                "S3 Storage requires a bucket name. Set 'URBAN_HEAT_S3_BUCKET' or 'AWS_S3_BUCKET'."
            )

        self.region_name = (
            region_name
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or "ap-south-1"
        )
        self.prefix = (prefix or os.getenv("URBAN_HEAT_S3_PREFIX") or DEFAULT_S3_PREFIX).strip("/")
        self.aws_manager = aws_manager or get_aws_manager()
        self._s3_client = None

        logger.info(
            "S3StorageAdapter initialized for bucket '%s' (region: %s, prefix: %s)",
            self.bucket_name,
            self.region_name,
            self.prefix,
        )

    def _get_client(self):
        """Lazy retrieval of validated Boto3 S3 client."""
        if self._s3_client is None:
            self._s3_client = self.aws_manager.get_client("s3", validate=False)
        return self._s3_client

    def _format_key(self, key: str) -> str:
        """Format full S3 key applying configured prefix."""
        clean = key.lstrip("/\\").replace("\\", "/")
        if self.prefix:
            if clean.startswith(self.prefix + "/"):
                return clean
            return f"{self.prefix}/{clean}"
        return clean

    def upload_file(
        self,
        local_path: Union[str, Path],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        source = Path(local_path).resolve()
        if not source.exists():
            raise FileNotFoundError(f"Local file not found for upload: {source}")

        s3_key = self._format_key(remote_key)
        client = self._get_client()

        if content_type is None:
            content_type, _ = mimetypes.guess_type(str(source))
            if content_type is None:
                if source.suffix in (".geojson", ".json"):
                    content_type = "application/geo+json" if source.suffix == ".geojson" else "application/json"
                elif source.suffix in (".tif", ".tiff"):
                    content_type = "image/tiff"
                else:
                    content_type = "application/octet-stream"

        extra_args: Dict[str, Any] = {
            "ContentType": content_type,
            "ServerSideEncryption": "AES256",
            # Security requirement 9: Strictly private. Never set public-read.
            "ACL": "private",
        }
        if metadata:
            # S3 user-defined metadata must be strings
            extra_args["Metadata"] = {k: str(v) for k, v in metadata.items()}

        try:
            logger.info("Uploading %s to s3://%s/%s (SSE: AES256, Private)", source.name, self.bucket_name, s3_key)
            client.upload_file(
                Filename=str(source),
                Bucket=self.bucket_name,
                Key=s3_key,
                ExtraArgs=extra_args,
            )
            return f"s3://{self.bucket_name}/{s3_key}"
        except Exception as err:
            logger.error("Failed to upload %s to S3: %s", source, err)
            raise _translate_s3_error(err, self.bucket_name, s3_key) from err

    def download_file(
        self,
        remote_key: str,
        target_local_path: Union[str, Path],
    ) -> Path:
        s3_key = self._format_key(remote_key)
        client = self._get_client()
        target = Path(target_local_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            logger.info("Downloading s3://%s/%s to %s", self.bucket_name, s3_key, target)
            client.download_file(
                Bucket=self.bucket_name,
                Key=s3_key,
                Filename=str(target),
            )
            return target
        except Exception as err:
            logger.error("Failed to download S3 key %s: %s", s3_key, err)
            raise _translate_s3_error(err, self.bucket_name, s3_key) from err

    def upload_bytes(
        self,
        data: bytes,
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
        content_type: Optional[str] = None,
    ) -> str:
        s3_key = self._format_key(remote_key)
        client = self._get_client()

        put_kwargs: Dict[str, Any] = {
            "Bucket": self.bucket_name,
            "Key": s3_key,
            "Body": data,
            "ServerSideEncryption": "AES256",
            # Security requirement 9: Strictly private.
            "ACL": "private",
        }
        if content_type:
            put_kwargs["ContentType"] = content_type
        if metadata:
            put_kwargs["Metadata"] = {k: str(v) for k, v in metadata.items()}

        try:
            client.put_object(**put_kwargs)
            return f"s3://{self.bucket_name}/{s3_key}"
        except Exception as err:
            raise _translate_s3_error(err, self.bucket_name, s3_key) from err

    def download_bytes(self, remote_key: str) -> bytes:
        s3_key = self._format_key(remote_key)
        client = self._get_client()
        try:
            resp = client.get_object(Bucket=self.bucket_name, Key=s3_key)
            return resp["Body"].read()
        except Exception as err:
            raise _translate_s3_error(err, self.bucket_name, s3_key) from err

    def upload_json(
        self,
        data: Union[dict, list],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        raw_bytes = json.dumps(data, indent=2).encode("utf-8")
        return self.upload_bytes(
            data=raw_bytes,
            remote_key=remote_key,
            metadata=metadata,
            content_type="application/json",
        )

    def download_json(self, remote_key: str) -> Union[dict, list]:
        raw_bytes = self.download_bytes(remote_key)
        return json.loads(raw_bytes.decode("utf-8"))

    def upload_geojson(
        self,
        geojson_data: Union[dict, str],
        remote_key: str,
        metadata: Optional[Dict[str, str]] = None,
    ) -> str:
        if isinstance(geojson_data, str):
            raw_bytes = geojson_data.encode("utf-8")
        else:
            raw_bytes = json.dumps(geojson_data, indent=2).encode("utf-8")

        meta = {"format": "GeoJSON"}
        if metadata:
            meta.update(metadata)

        return self.upload_bytes(
            data=raw_bytes,
            remote_key=remote_key,
            metadata=meta,
            content_type="application/geo+json",
        )

    def download_geojson(self, remote_key: str) -> dict:
        data = self.download_json(remote_key)
        if not isinstance(data, dict):
            raise ValueError(f"Expected GeoJSON FeatureCollection dict, got {type(data)}")
        return data

    def upload_raster(
        self,
        data: np.ndarray,
        remote_key: str,
        meta: Dict[str, Any],
    ) -> str:
        s3_key = self._format_key(remote_key)
        clean_meta = _sanitize_raster_meta(meta, data)

        s3_metadata = {
            "crs": str(clean_meta.get("crs", "")),
            "transform": json.dumps(list(clean_meta.get("transform", []))),
            "nodata": str(clean_meta.get("nodata", "")),
            "shape": json.dumps(list(data.shape)),
            "dtype": str(data.dtype),
        }

        if RASTERIO_AVAILABLE:
            buf = io.BytesIO()
            with MemoryFile() as memfile:
                with memfile.open(**clean_meta) as dst:
                    if data.ndim == 2:
                        dst.write(data, 1)
                    else:
                        dst.write(data)
                buf.write(memfile.read())
            raster_bytes = buf.getvalue()
        else:
            # Fallback: compress numpy array
            buf = io.BytesIO()
            np.savez_compressed(buf, data=data)
            raster_bytes = buf.getvalue()
            s3_metadata["serialization"] = "npz"

        # Also store companion JSON metadata object for multi-client inspection
        meta_key = f"{s3_key}.meta.json"
        self.upload_json(
            _serialize_meta_for_json(clean_meta),
            remote_key=meta_key,
        )

        return self.upload_bytes(
            data=raster_bytes,
            remote_key=s3_key,
            metadata=s3_metadata,
            content_type="image/tiff" if RASTERIO_AVAILABLE else "application/octet-stream",
        )

    def download_raster(self, remote_key: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        s3_key = self._format_key(remote_key)
        raw_bytes = self.download_bytes(s3_key)

        # Retrieve companion or header metadata
        meta = {}
        try:
            meta_key = f"{s3_key}.meta.json"
            meta_json = self.download_json(meta_key)
            if isinstance(meta_json, dict):
                meta = _deserialize_meta_from_json(meta_json)
        except Exception:
            # Fallback to S3 object headers
            obj_meta = self.get_metadata(s3_key).get("Metadata", {})
            if "crs" in obj_meta:
                meta["crs"] = obj_meta["crs"]
            if "transform" in obj_meta:
                try:
                    meta["transform"] = json.loads(obj_meta["transform"])
                except Exception:
                    pass
            if "nodata" in obj_meta and obj_meta["nodata"]:
                try:
                    meta["nodata"] = float(obj_meta["nodata"])
                except Exception:
                    pass

        if RASTERIO_AVAILABLE:
            try:
                with MemoryFile(raw_bytes) as memfile:
                    with memfile.open() as src:
                        data = src.read(1) if src.count == 1 else src.read()
                        meta.update(src.meta)
                        return data, meta
            except Exception:
                pass

        # Try npz extraction
        try:
            with np.load(io.BytesIO(raw_bytes)) as loaded:
                data = loaded["data"]
            return data, meta
        except Exception as err:
            raise ValueError(f"Could not decode raster bytes from s3://{self.bucket_name}/{s3_key}: {err}") from err

    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        full_prefix = self._format_key(prefix)
        client = self._get_client()

        paginator = client.get_paginator("list_objects_v2")
        results = []

        try:
            for page in paginator.paginate(Bucket=self.bucket_name, Prefix=full_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if not key.endswith(".meta.json"):
                        results.append({
                            "key": key,
                            "size": obj["Size"],
                            "last_modified": obj["LastModified"].isoformat() if hasattr(obj["LastModified"], "isoformat") else str(obj["LastModified"]),
                            "etag": obj.get("ETag", "").strip('"'),
                        })
            return results
        except Exception as err:
            raise _translate_s3_error(err, self.bucket_name, full_prefix) from err

    def exists(self, remote_key: str) -> bool:
        s3_key = self._format_key(remote_key)
        client = self._get_client()
        try:
            client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return True
        except Exception:
            return False

    def delete(self, remote_key: str) -> bool:
        s3_key = self._format_key(remote_key)
        client = self._get_client()
        try:
            client.delete_object(Bucket=self.bucket_name, Key=s3_key)
            # Also delete companion metadata if exists
            meta_key = f"{s3_key}.meta.json"
            try:
                client.delete_object(Bucket=self.bucket_name, Key=meta_key)
            except Exception:
                pass
            return True
        except Exception as err:
            logger.error("Failed to delete S3 key %s: %s", s3_key, err)
            return False

    def get_metadata(self, remote_key: str) -> Dict[str, Any]:
        s3_key = self._format_key(remote_key)
        client = self._get_client()
        try:
            resp = client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return {
                "size": resp.get("ContentLength"),
                "content_type": resp.get("ContentType"),
                "last_modified": resp.get("LastModified"),
                "Metadata": resp.get("Metadata", {}),
                "server_side_encryption": resp.get("ServerSideEncryption"),
            }
        except Exception as err:
            raise _translate_s3_error(err, self.bucket_name, s3_key) from err


# ============================================================================
# Helpers for Raster Metadata Serialization & CRS Preservation
# ============================================================================

def _sanitize_raster_meta(meta: Dict[str, Any], data: np.ndarray) -> Dict[str, Any]:
    """Sanitize and build clean metadata dictionary for raster storage."""
    clean = dict(meta)
    if "driver" not in clean:
        clean["driver"] = "GTiff"
    if "count" not in clean:
        clean["count"] = 1 if data.ndim == 2 else data.shape[0]
    if "height" not in clean:
        clean["height"] = data.shape[0] if data.ndim == 2 else data.shape[1]
    if "width" not in clean:
        clean["width"] = data.shape[1] if data.ndim == 2 else data.shape[2]
    if "dtype" not in clean:
        clean["dtype"] = str(data.dtype)
    if "transform" in clean and isinstance(clean["transform"], (list, tuple)):
        try:
            from affine import Affine
            clean["transform"] = Affine(*clean["transform"][:6])
        except Exception:
            pass
    return clean


def _serialize_meta_for_json(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Convert rasterio metadata (Affine transform, CRS object) to JSON-serializable types."""
    out = {}
    for k, v in meta.items():
        if hasattr(v, "to_string"):
            out[k] = v.to_string()
        elif hasattr(v, "__iter__") and not isinstance(v, (str, dict, list)):
            out[k] = list(v)
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = str(v) if not isinstance(v, (int, float, bool, list, dict, type(None))) else v
    return out


def _deserialize_meta_from_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Restore Affine transform and CRS from serialized JSON."""
    out = dict(data)
    if "transform" in out and isinstance(out["transform"], list):
        try:
            from affine import Affine
            out["transform"] = Affine(*out["transform"][:6])
        except Exception:
            pass
    return out


def _translate_s3_error(err: Exception, bucket: str, key: str) -> Exception:
    """Translates botocore S3 errors into clear, actionable exceptions."""
    err_str = str(err)
    if "NoSuchBucket" in err_str or "The specified bucket does not exist" in err_str:
        return AWSConfigurationError(f"Target S3 bucket '{bucket}' does not exist. Verify URBAN_HEAT_S3_BUCKET.")
    if "NoSuchKey" in err_str or "The specified key does not exist" in err_str or "404" in err_str:
        return FileNotFoundError(f"S3 Object not found: s3://{bucket}/{key}")
    if "AccessDenied" in err_str:
        return AWSMissingPermissionsError(
            f"Access Denied on s3://{bucket}/{key}. Ensure the IAM identity has s3:GetObject, s3:PutObject, s3:ListBucket permissions."
        )
    if "ExpiredToken" in err_str:
        return AWSCredentialsExpiredError("AWS temporary security token expired while accessing S3.")
    return AWSAuthenticationError(f"S3 operation failed on s3://{bucket}/{key}: {err}")


# ============================================================================
# Factory & Sync Utilities
# ============================================================================

_DEFAULT_STORAGE_ADAPTER: Optional[StorageAdapter] = None


def get_storage_adapter(
    backend: Optional[str] = None,
    config: Optional[StorageConfig] = None,
    refresh: bool = False,
) -> StorageAdapter:
    """
    Returns the configured StorageAdapter (LocalStorageAdapter or S3StorageAdapter).
    Supports switching between LOCAL and S3 storage through configuration.
    """
    global _DEFAULT_STORAGE_ADAPTER
    if _DEFAULT_STORAGE_ADAPTER is not None and not refresh and backend is None and config is None:
        return _DEFAULT_STORAGE_ADAPTER

    cfg = config or StorageConfig.from_env()
    selected_backend = (backend or cfg.backend).upper()

    if selected_backend == "S3":
        if not cfg.bucket_name:
            logger.warning("STORAGE_BACKEND is S3 but no bucket name was provided. Defaulting to LOCAL storage.")
            adapter = LocalStorageAdapter(root_dir=cfg.local_root)
        else:
            adapter = S3StorageAdapter(
                bucket_name=cfg.bucket_name,
                region_name=cfg.region_name,
                prefix=cfg.prefix,
            )
    else:
        adapter = LocalStorageAdapter(root_dir=cfg.local_root)

    if backend is None and config is None:
        _DEFAULT_STORAGE_ADAPTER = adapter

    return adapter


def sync_datasets_to_s3(
    city_name: Optional[str] = None,
    s3_adapter: Optional[S3StorageAdapter] = None,
    data_dir: Optional[Union[str, Path]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Uploads existing satellite datasets (GeoJSON, rasters, and models) to Amazon S3.
    Preserves existing directory structures and coordinate reference systems.
    
    Parameters:
    -----------
    city_name : str, optional
        Specific city to upload (e.g. 'pune'). If None, uploads all cities in data_dir.
    s3_adapter : S3StorageAdapter, optional
        Initialized S3 adapter.
    data_dir : Path, optional
        Root directory containing city datasets (defaults to DATA_DIR).
    dry_run : bool
        If True, discovers files and plans uploads without uploading.
    """
    base_dir = Path(data_dir or DATA_DIR).resolve()
    if not base_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {base_dir}")

    adapter = s3_adapter or get_storage_adapter(backend="S3")
    if not isinstance(adapter, S3StorageAdapter):
        raise AWSConfigurationError("sync_datasets_to_s3 requires an active S3StorageAdapter.")

    # Target cities
    if city_name:
        target_cities = [base_dir / city_name.lower()]
    else:
        target_cities = [p for p in base_dir.iterdir() if p.is_dir()]

    uploaded_files: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    total_bytes = 0

    for city_path in target_cities:
        if not city_path.exists():
            logger.warning("City path does not exist: %s", city_path)
            continue

        c_name = city_path.name
        logger.info("Scanning dataset files for city: %s", c_name)

        for file_path in city_path.rglob("*"):
            if not file_path.is_file() or file_path.name.endswith(".meta.json"):
                continue

            rel_path = file_path.relative_to(base_dir)
            s3_key = str(rel_path).replace("\\", "/")
            file_size = file_path.stat().st_size

            content_type = "application/octet-stream"
            if file_path.suffix == ".geojson":
                content_type = "application/geo+json"
            elif file_path.suffix in (".tif", ".tiff"):
                content_type = "image/tiff"
            elif file_path.suffix == ".json":
                content_type = "application/json"
            elif file_path.suffix == ".joblib":
                content_type = "application/x-joblib"

            item_info = {
                "city": c_name,
                "local_path": str(file_path),
                "s3_key": s3_key,
                "size_bytes": file_size,
                "content_type": content_type,
            }

            if not dry_run:
                try:
                    adapter.upload_file(
                        local_path=file_path,
                        remote_key=s3_key,
                        content_type=content_type,
                        metadata={"city": c_name, "managed_by": "urban-iq-dss"},
                    )
                    item_info["status"] = "uploaded"
                    uploaded_files.append(item_info)
                    total_bytes += file_size
                except Exception as err:
                    logger.error("Failed to upload %s: %s", file_path, err)
                    item_info["status"] = "error"
                    item_info["error"] = str(err)
                    skipped_files.append(str(file_path))
            else:
                item_info["status"] = "planned"
                uploaded_files.append(item_info)
                total_bytes += file_size

    return {
        "status": "complete" if not skipped_files else "partial",
        "dry_run": dry_run,
        "bucket": adapter.bucket_name,
        "total_files": len(uploaded_files),
        "total_bytes": total_bytes,
        "uploaded": uploaded_files,
        "skipped": skipped_files,
    }
