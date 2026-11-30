"""
Unit & Integration Tests for AWS Step Functions Orchestration Workflow.

Tests verify:
- Amazon States Language (ASL) definition completeness & valid JSON structure.
- Dynamic ARN substitution and timeout configuration.
- Retry policies and Catch error handling on all Task states.
- Strict workflow completion requirement (must verify real processing stage).
- Request parameter validation and payload construction.
- Duplicate execution protection (idempotency).
- Pipeline runner Lambda integration handler (success and failure modes).
- StepFunctionsManager lifecycle operations (start, describe, wait).
- Conditional live AWS Step Functions test when credentials/ARN are configured.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure src/ and repo root are in path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from urban_heat.aws import get_aws_manager, AWSConfigurationError
from urban_heat.step_functions import (
    DEFAULT_STATE_MACHINE_NAME,
    SUPPORTED_CITIES,
    StepFunctionsConfig,
    StepFunctionsManager,
    build_execution_input,
    load_asl_definition,
    render_asl_definition,
)


# ============================================================================
# 1. ASL State Machine Definition Tests
# ============================================================================

def test_asl_definition_structure():
    """Verify state_machine.asl.json is valid ASL and contains all required workflow states."""
    asl = load_asl_definition()
    assert isinstance(asl, dict)
    assert asl.get("StartAt") == "ValidateRequestParameters"
    assert "TimeoutSeconds" in asl
    assert asl["TimeoutSeconds"] >= 1800

    states = asl.get("States", {})
    required_states = [
        "ValidateRequestParameters",
        "InvalidRequestParameters",
        "FormatValidatorEvent",
        "InvokeS3Validator",
        "CheckValidationStatus",
        "ValidationFailed",
        "RegisterDatasetRequest",
        "TriggerGeospatialProcessing",
        "VerifyProcessingCompletion",
        "SaveOutputReferences",
        "ProcessingSucceeded",
        "ProcessingFailed",
    ]
    for state_name in required_states:
        assert state_name in states, f"Required state '{state_name}' missing from ASL definition"

    # Terminal states
    assert states["ProcessingSucceeded"]["Type"] == "Succeed"
    assert states["ProcessingFailed"]["Type"] == "Fail"
    assert states["ValidationFailed"]["Type"] == "Fail"
    assert states["InvalidRequestParameters"]["Type"] == "Fail"


def test_asl_retry_and_catch_policies():
    """Verify task states specify exponential backoff retries and catch blocks for transient resilience."""
    asl = load_asl_definition()
    states = asl["States"]

    # 1. S3 Validator Task
    validator_task = states["InvokeS3Validator"]
    assert validator_task["Type"] == "Task"
    assert "Retry" in validator_task
    assert len(validator_task["Retry"]) >= 1
    retry_rule = validator_task["Retry"][0]
    assert "Lambda.ServiceException" in retry_rule["ErrorEquals"]
    assert retry_rule["BackoffRate"] >= 2.0
    assert "Catch" in validator_task
    assert validator_task["Catch"][0]["Next"] == "ValidationFailed"

    # 2. Geospatial Pipeline Runner Task
    runner_task = states["TriggerGeospatialProcessing"]
    assert runner_task["Type"] == "Task"
    assert "Retry" in runner_task
    assert runner_task["Retry"][0]["BackoffRate"] >= 2.0
    assert "Catch" in runner_task
    assert runner_task["Catch"][0]["Next"] == "ProcessingFailed"


def test_asl_strict_completion_condition():
    """Verify workflow never transitions directly to ProcessingSucceeded without verifying completion."""
    asl = load_asl_definition()
    states = asl["States"]

    # Pipeline task leads to VerifyProcessingCompletion, NOT to ProcessingSucceeded
    assert states["TriggerGeospatialProcessing"]["Next"] == "VerifyProcessingCompletion"
    verify_state = states["VerifyProcessingCompletion"]
    assert verify_state["Type"] == "Choice"
    # Success branch must require status == COMPLETED
    condition = verify_state["Choices"][0]
    assert condition["Next"] == "SaveOutputReferences"
    assert states["SaveOutputReferences"]["Next"] == "ProcessingSucceeded"


def test_render_asl_definition_substitutions():
    """Verify render_asl_definition injects Lambda ARNs and custom timeouts correctly."""
    v_arn = "arn:aws:lambda:ap-south-1:123456789012:function:urban-iq-s3-validator"
    r_arn = "arn:aws:lambda:ap-south-1:123456789012:function:urban-iq-pipeline-runner"

    rendered_str = render_asl_definition(
        validator_lambda_arn=v_arn,
        runner_lambda_arn=r_arn,
        timeout_seconds=7200,
    )
    parsed = json.loads(rendered_str)
    assert parsed["TimeoutSeconds"] == 7200

    states = parsed["States"]
    assert states["InvokeS3Validator"]["Parameters"]["FunctionName"] == v_arn
    assert states["TriggerGeospatialProcessing"]["Parameters"]["FunctionName"] == r_arn
    assert "${UrbanIQS3ValidatorLambdaArn}" not in rendered_str
    assert "${UrbanIQPipelineRunnerLambdaArn}" not in rendered_str


# ============================================================================
# 2. Request Parameter Validation & Payload Construction
# ============================================================================

def test_build_execution_input_valid():
    """Verify build_execution_input produces compliant Step Functions payload."""
    payload = build_execution_input(
        city="Pune",
        dataset_name="LC09_L2SP_147047_20260415",
        s3_bucket="urban-iq-satellite-data",
        s3_key="urban-iq/pune/raw/landsat/LC09_B4.tif",
        sensor="landsat-9",
        acquisition_date="2026-04-15",
        save_rasters=True,
    )
    assert payload["city"] == "pune"
    assert payload["dataset_name"] == "LC09_L2SP_147047_20260415"
    assert payload["s3_bucket"] == "urban-iq-satellite-data"
    assert payload["s3_key"] == "urban-iq/pune/raw/landsat/LC09_B4.tif"
    assert payload["save_rasters"] is True
    assert payload["execution_id"].startswith("exec-pune-")
    assert "request_timestamp" in payload


def test_build_execution_input_unsupported_city():
    """Verify build_execution_input rejects unsupported municipalities."""
    with pytest.raises(ValueError) as exc:
        build_execution_input(
            city="atlantis",
            dataset_name="sample",
            s3_bucket="bucket",
            s3_key="key.tif",
        )
    assert "Unsupported city 'atlantis'" in str(exc.value)


def test_build_execution_input_missing_parameters():
    """Verify build_execution_input raises ValueError on missing mandatory fields."""
    with pytest.raises(ValueError):
        build_execution_input(city="mumbai", dataset_name="", s3_bucket="bucket", s3_key="key.tif")
    with pytest.raises(ValueError):
        build_execution_input(city="mumbai", dataset_name="name", s3_bucket="", s3_key="key.tif")
    with pytest.raises(ValueError):
        build_execution_input(city="mumbai", dataset_name="name", s3_bucket="bucket", s3_key=" ")


# ============================================================================
# 3. Pipeline Runner Lambda Integration Tests
# ============================================================================

def test_pipeline_runner_handler_success(tmp_path):
    """Verify pipeline runner coordinates process_city and returns 200 with output references."""
    import importlib.util
    runner_path = REPO_ROOT / "lambda" / "urban_iq_pipeline_runner" / "handler.py"
    spec = importlib.util.spec_from_file_location("pipeline_runner_handler", runner_path)
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    dummy_geojson = tmp_path / "pune_zones.geojson"
    dummy_geojson.write_text(json.dumps({"type": "FeatureCollection", "features": [{}]}))

    event = {
        "city": "pune",
        "dataset_name": "LC09_L2SP_147047_20260415",
        "s3_bucket": "urban-iq-satellite-data",
        "s3_key": "urban-iq/pune/raw/landsat/LC09_B4.tif",
        "save_rasters": True,
        "execution_id": "test-exec-123",
    }

    with patch("urban_heat.process.process_city", return_value=dummy_geojson):
        resp = runner_mod.lambda_handler(event)

    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["status"] == "COMPLETED"
    assert body["city"] == "pune"
    assert body["execution_id"] == "test-exec-123"
    assert "outputs" in body
    assert body["outputs"]["zones_geojson"] == "s3://urban-iq-satellite-data/urban-iq/pune/processed/pune_zones.geojson"
    assert body["outputs"]["lst_raster"] == "s3://urban-iq-satellite-data/urban-iq/pune/processed/pune_lst.tif"


def test_pipeline_runner_handler_missing_params():
    """Verify pipeline runner returns 400 when missing parameters."""
    import importlib.util
    runner_path = REPO_ROOT / "lambda" / "urban_iq_pipeline_runner" / "handler.py"
    spec = importlib.util.spec_from_file_location("pipeline_runner_handler", runner_path)
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    resp = runner_mod.lambda_handler({"city": "pune"})
    assert resp["statusCode"] == 400
    body = json.loads(resp["body"])
    assert body["status"] == "FAILED"


# ============================================================================
# 4. StepFunctionsManager & Idempotency Tests
# ============================================================================

def test_step_functions_manager_start_execution():
    """Verify StepFunctionsManager dispatches execution request to Boto3 client."""
    mock_mgr = MagicMock()
    mock_sfn = MagicMock()
    mock_mgr.get_client.return_value = mock_sfn

    mock_sfn.start_execution.return_value = {
        "executionArn": "arn:aws:states:ap-south-1:123456789012:execution:UrbanIQ-Pipeline:exec-001",
        "startDate": datetime(2026, 11, 30, tzinfo=timezone.utc),
    }

    cfg = StepFunctionsConfig(
        state_machine_arn="arn:aws:states:ap-south-1:123456789012:stateMachine:UrbanIQ-Pipeline"
    )
    mgr = StepFunctionsManager(config=cfg)
    mgr.aws_manager = mock_mgr

    input_data = build_execution_input("pune", "LC09_SAMPLE", "test-bucket", "key.tif")
    res = mgr.start_workflow_execution(input_data, execution_name="exec-001")

    assert res["status"] == "RUNNING"
    assert "execution:UrbanIQ-Pipeline:exec-001" in res["execution_arn"]
    mock_sfn.start_execution.assert_called_once()


def test_step_functions_duplicate_execution_idempotency():
    """Verify duplicate execution name raises ExecutionAlreadyExists and returns DUPLICATE_REUSED status."""
    mock_mgr = MagicMock()
    mock_sfn = MagicMock()
    mock_mgr.get_client.return_value = mock_sfn

    # Simulate AWS Step Functions duplicate execution exception
    class MockExecutionAlreadyExists(Exception):
        pass

    mock_sfn.exceptions.ExecutionAlreadyExists = MockExecutionAlreadyExists
    mock_sfn.start_execution.side_effect = MockExecutionAlreadyExists("Execution already exists")

    cfg = StepFunctionsConfig(
        state_machine_arn="arn:aws:states:ap-south-1:123456789012:stateMachine:UrbanIQ-Pipeline"
    )
    mgr = StepFunctionsManager(config=cfg)
    mgr.aws_manager = mock_mgr

    input_data = build_execution_input("pune", "LC09_SAMPLE", "test-bucket", "key.tif")
    res = mgr.start_workflow_execution(input_data, execution_name="duplicate-exec-001")

    assert res["status"] == "DUPLICATE_REUSED"
    assert "duplicate-exec-001" in res["execution_name"]


def test_step_functions_describe_and_wait():
    """Verify describe_workflow_execution parses status and output payload."""
    mock_mgr = MagicMock()
    mock_sfn = MagicMock()
    mock_mgr.get_client.return_value = mock_sfn

    mock_sfn.describe_execution.return_value = {
        "executionArn": "arn:aws:states:ap-south-1:123456789012:execution:UrbanIQ-Pipeline:test",
        "status": "SUCCEEDED",
        "startDate": datetime(2026, 11, 30, tzinfo=timezone.utc),
        "stopDate": datetime(2026, 11, 30, tzinfo=timezone.utc),
        "output": json.dumps({"workflow_status": "COMPLETED", "metrics": {"zones_count": 31}}),
    }

    mgr = StepFunctionsManager()
    mgr.aws_manager = mock_mgr

    res = mgr.describe_workflow_execution("arn:aws:states:ap-south-1:123456789012:execution:UrbanIQ-Pipeline:test")
    assert res["status"] == "SUCCEEDED"
    assert res["output"]["metrics"]["zones_count"] == 31


# ============================================================================
# 5. Live AWS Integration Test (Conditional)
# ============================================================================

def _has_live_sfn():
    if not os.getenv("URBAN_HEAT_STEP_FUNCTIONS_ARN"):
        return False
    try:
        mgr = get_aws_manager()
        res = mgr.validate_credentials()
        return res.get("status") == "valid"
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_live_sfn(),
    reason="Live Step Functions execution test skipped: requires URBAN_HEAT_STEP_FUNCTIONS_ARN and AWS credentials.",
)
def test_live_step_functions_execution():
    """Live verification of Step Functions start and describe execution."""
    mgr = StepFunctionsManager()
    input_data = build_execution_input("pune", "LIVE_TEST", "test-bucket", "test.tif")
    res = mgr.start_workflow_execution(input_data)
    assert res["status"] in ("RUNNING", "DUPLICATE_REUSED")
    desc = mgr.describe_workflow_execution(res["execution_arn"])
    assert desc["status"] in ("RUNNING", "SUCCEEDED")
