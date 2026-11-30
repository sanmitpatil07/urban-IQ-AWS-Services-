#!/usr/bin/env python3
"""
CLI script to sync and upload existing satellite datasets to Amazon S3.

Supports:
- GeoJSON zone partitions (LST, NDVI, NDBI attributes)
- Model artifacts (joblib, json)
- Raw / clipped GeoTIFF rasters
- Previews with --dry-run
"""

import argparse
import os
import sys
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure src/ is on Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from urban_heat.storage import S3StorageAdapter, sync_datasets_to_s3
from urban_heat.aws import get_aws_manager, AWSAuthenticationError, AWSConfigurationError


def main():
    parser = argparse.ArgumentParser(
        description="Upload existing Urban-IQ satellite datasets to Amazon S3."
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=os.getenv("URBAN_HEAT_S3_BUCKET") or os.getenv("AWS_S3_BUCKET"),
        help="Target S3 bucket name (or set URBAN_HEAT_S3_BUCKET env var)",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-south-1",
        help="AWS Region (default: ap-south-1)",
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="Specific city to sync (e.g., 'pune', 'mumbai'). Default: all cities in data/",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=os.getenv("URBAN_HEAT_S3_PREFIX") or "urban-iq",
        help="S3 key prefix (default: urban-iq)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan files and display upload plan without performing S3 writes",
    )

    args = parser.parse_args()

    if not args.bucket and not args.dry_run:
        print("Error: Target S3 bucket name must be provided via --bucket or URBAN_HEAT_S3_BUCKET / AWS_S3_BUCKET env var.")
        sys.exit(1)

    print("===================================================================")
    print(" Urban-IQ: Satellite Dataset Amazon S3 Synchronization")
    print("===================================================================")
    print(f" Bucket       : {args.bucket or '[Dry-run preview: no bucket required]'}")
    print(f" Region       : {args.region}")
    print(f" Prefix       : {args.prefix}")
    print(f" Target City  : {args.city or 'All Metropolitan Metros'}")
    print(f" Mode         : {'DRY RUN (Preview Only)' if args.dry_run else 'LIVE UPLOAD'}")
    print("===================================================================\n")

    try:
        if not args.dry_run:
            aws_mgr = get_aws_manager()
            print("Validating AWS credentials with STS...")
            identity = aws_mgr.validate_credentials()
            print(f"Authenticated as: {identity['arn']} (Account: {identity['account']})")

            adapter = S3StorageAdapter(
                bucket_name=args.bucket,
                region_name=args.region,
                prefix=args.prefix,
                aws_manager=aws_mgr,
            )
        else:
            # In dry-run mode without credentials, initialize with dummy bucket for planning
            adapter = S3StorageAdapter(
                bucket_name=args.bucket or "dry-run-preview-bucket",
                region_name=args.region,
                prefix=args.prefix,
            )

        result = sync_datasets_to_s3(
            city_name=args.city,
            s3_adapter=adapter,
            dry_run=args.dry_run,
        )

        print(f"\nDiscovered {result['total_files']} dataset files ({result['total_bytes'] / (1024*1024):.2f} MB):")
        for item in result["uploaded"]:
            status_tag = "[PLAN]" if args.dry_run else "[UPLOADED]"
            print(f"  {status_tag} {item['local_path']} -> s3://{result['bucket']}/{item['s3_key']} ({item['size_bytes'] / 1024:.1f} KB)")

        if result["skipped"]:
            print("\nSkipped or Failed files:")
            for skipped in result["skipped"]:
                print(f"  [ERROR] {skipped}")

        print("\nSync completed successfully.")

    except (AWSAuthenticationError, AWSConfigurationError) as err:
        print(f"\nAWS Error: {err}")
        sys.exit(1)
    except Exception as err:
        print(f"\nExecution error: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
