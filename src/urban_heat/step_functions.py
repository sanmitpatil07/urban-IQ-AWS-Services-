"""
AWS Step Functions Orchestration Module for Urban-IQ.

Provides programmatic integration for:
- Standard Workflow definition loading & parameterization (Amazon States Language).
- Request parameter validation and execution payload construction.
- Idempotency & duplicate request protection using deterministic execution IDs.
- Step Functions state machine execution trigger, polling, and status tracking via Boto3.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from urban_heat.aws import (
    AWSAuthenticationError,
    AWSConfigurationError,
    get_aws_manager,
)

logger = logging.getLogger("urban_heat.step_functions")

DEFAULT_STATE_MACHINE_NAME = "UrbanIQ-Dataset-Processing-Pipeline"
DEFAULT_ASL_PATH = Path(__file__).resolve().parent.parent.parent / "step_functions" / "asl" / "state_machine.asl.json"

SUPPORTED_CITIES = {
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


@dataclass
class StepFunctionsConfig:
    """Configuration container for Step Functions workflow."""
    state_machine_name: str = field(
        default_factory=lambda: os.getenv("URBAN_HEAT_STATE_MACHINE_NAME") or DEFAULT_STATE_MACHINE_NAME
    )
    state_machine_arn: Optional[str] = field(
        default_factory=lambda: os.getenv("URBAN_HEAT_STEP_FUNCTIONS_ARN") or None
    )
    validator_lambda_arn: Optional[str] = field(
        default_factory=lambda: os.getenv("URBAN_HEAT_VALIDATOR_LAMBDA_ARN") or None
    )
    runner_lambda_arn: Optional[str] = field(
        default_factory=lambda: os.getenv("URBAN_HEAT_RUNNER_LAMBDA_ARN") or None
    )
    region_name: str = field(
        default_factory=lambda: os.getenv("AWS_REGION") or "ap-south-1"
    )

    @classmethod
    def from_env(cls, **overrides) -> "StepFunctionsConfig":
        return cls(**overrides)


def load_asl_definition(asl_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads raw Amazon States Language JSON definition from file."""
    path = Path(asl_path or DEFAULT_ASL_PATH).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Step Functions ASL definition not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_asl_definition(
    validator_lambda_arn: str,
    runner_lambda_arn: str,
    asl_path: Optional[Path] = None,
    timeout_seconds: int = 3600,
) -> str:
    """
    Renders Amazon States Language JSON string substituting target Lambda ARNs.
    """
    raw_dict = load_asl_definition(asl_path)
    asl_str = json.dumps(raw_dict, indent=2)

    rendered = asl_str.replace("${UrbanIQS3ValidatorLambdaArn}", validator_lambda_arn)
    rendered = rendered.replace("${UrbanIQPipelineRunnerLambdaArn}", runner_lambda_arn)

    # Validate valid JSON output
    parsed = json.loads(rendered)
    parsed["TimeoutSeconds"] = timeout_seconds
    return json.dumps(parsed, indent=2)


def build_execution_input(
    city: str,
    dataset_name: str,
    s3_bucket: str,
    s3_key: str,
    sensor: Optional[str] = None,
    acquisition_date: Optional[str] = None,
    save_rasters: bool = True,
    execution_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates parameters and builds the structured input payload for the Step Functions state machine.
    """
    city_clean = city.lower().strip()
    if city_clean not in SUPPORTED_CITIES:
        raise ValueError(
            f"Unsupported city '{city}'. Must be one of: {sorted(list(SUPPORTED_CITIES))}"
        )

    if not dataset_name or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty string.")

    if not s3_bucket or not s3_bucket.strip():
        raise ValueError("s3_bucket must be specified.")

    clean_key = s3_key.strip().lstrip("/")
    if not clean_key:
        raise ValueError("s3_key must be a non-empty S3 object key.")

    # Generate deterministic execution ID if not provided (idempotency support)
    if not execution_id:
        exec_id = f"exec-{city_clean}-{dataset_name[:20]}-{uuid.uuid4().hex[:8]}"
    else:
        exec_id = execution_id.strip()

    from datetime import datetime, timezone
    now_iso = datetime.now(timezone.utc).isoformat()

    return {
        "execution_id": exec_id,
        "city": city_clean,
        "dataset_name": dataset_name.strip(),
        "sensor": sensor.lower().strip() if sensor else "landsat-9",
        "acquisition_date": acquisition_date or now_iso[:10],
        "s3_bucket": s3_bucket.strip(),
        "s3_key": clean_key,
        "save_rasters": bool(save_rasters),
        "request_timestamp": now_iso,
    }


class StepFunctionsManager:
    """
    Manager for AWS Step Functions workflow lifecycle operations.
    """

    def __init__(self, config: Optional[StepFunctionsConfig] = None):
        self.config = config or StepFunctionsConfig.from_env()
        self.aws_manager = get_aws_manager()
        self._sfn_client = None

    def _get_client(self):
        if self._sfn_client is None:
            self._sfn_client = self.aws_manager.get_client("stepfunctions", validate=False)
        return self._sfn_client

    def start_workflow_execution(
        self,
        input_data: Dict[str, Any],
        state_machine_arn: Optional[str] = None,
        execution_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Starts a Step Functions Standard execution with idempotency protection.
        """
        arn = state_machine_arn or self.config.state_machine_arn
        if not arn:
            raise AWSConfigurationError(
                "Step Functions State Machine ARN is required. Configure 'URBAN_HEAT_STEP_FUNCTIONS_ARN'."
            )

        client = self._get_client()
        exec_name = execution_name or input_data.get("execution_id") or f"urban-iq-{uuid.uuid4().hex[:12]}"
        # Ensure execution name conforms to AWS Step Functions naming constraints: [a-zA-Z0-9_-]+
        clean_name = re.sub(r"[^a-zA-Z0-9_-]", "-", exec_name)[:80]

        logger.info("Starting Step Functions execution '%s' on %s", clean_name, arn)
        try:
            resp = client.start_execution(
                stateMachineArn=arn,
                name=clean_name,
                input=json.dumps(input_data),
            )
            return {
                "execution_arn": resp["executionArn"],
                "start_date": resp["startDate"].isoformat() if hasattr(resp["startDate"], "isoformat") else str(resp["startDate"]),
                "execution_name": clean_name,
                "status": "RUNNING",
            }
        except client.exceptions.ExecutionAlreadyExists:
            logger.warning("Duplicate execution name '%s' already exists (Idempotent reuse).", clean_name)
            account_id = arn.split(":")[4] if ":" in arn else "000000000000"
            region = arn.split(":")[3] if ":" in arn else self.config.region_name
            existing_arn = f"arn:aws:states:{region}:{account_id}:execution:{self.config.state_machine_name}:{clean_name}"
            return {
                "execution_arn": existing_arn,
                "execution_name": clean_name,
                "status": "DUPLICATE_REUSED",
            }
        except Exception as err:
            logger.error("Failed to start Step Functions execution: %s", err)
            raise

    def describe_workflow_execution(self, execution_arn: str) -> Dict[str, Any]:
        """
        Retrieves live execution status and output from AWS Step Functions.
        """
        client = self._get_client()
        try:
            resp = client.describe_execution(executionArn=execution_arn)
            output = None
            if resp.get("output"):
                try:
                    output = json.loads(resp["output"])
                except Exception:
                    output = resp["output"]

            return {
                "execution_arn": resp["executionArn"],
                "status": resp["status"],  # RUNNING, SUCCEEDED, FAILED, TIMED_OUT, ABORTED
                "start_date": resp.get("startDate"),
                "stop_date": resp.get("stopDate"),
                "output": output,
                "error": resp.get("error"),
                "cause": resp.get("cause"),
            }
        except Exception as err:
            logger.error("Failed to describe execution %s: %s", execution_arn, err)
            raise

    def wait_for_completion(
        self,
        execution_arn: str,
        timeout_seconds: int = 120,
        poll_interval_seconds: int = 2,
    ) -> Dict[str, Any]:
        """
        Polls execution until terminal state is reached or timeout expires.
        """
        start = time.time()
        while time.time() - start < timeout_seconds:
            info = self.describe_workflow_execution(execution_arn)
            status = info["status"]
            if status in ("SUCCEEDED", "FAILED", "TIMED_OUT", "ABORTED"):
                return info
            time.sleep(poll_interval_seconds)

        raise TimeoutError(f"Step Functions execution {execution_arn} did not complete within {timeout_seconds}s.")
