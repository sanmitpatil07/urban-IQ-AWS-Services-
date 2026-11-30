"""Unit tests for Urban-IQ Amazon CloudWatch monitoring integration.

Tests verify:
1. Structured JSON format compliance (timestamp, service_name, dataset_id, city, stage, execution_id, status, error_message).
2. Security redaction of sensitive credentials, access keys, session tokens, and passwords.
3. Simulation of a successful workflow execution log emission.
4. Simulation of a controlled failure workflow log emission with error diagnostic details.
5. Verification of alarm and log group schema definitions and retention policies.
"""

import json
import logging
import re
import pytest

from src.urban_heat.monitoring import (
    StructuredJsonFormatter,
    get_structured_logger,
    log_event,
    redact_sensitive_data,
    CLOUDWATCH_LOG_GROUPS,
    CLOUDWATCH_ALARMS,
)


class TestStructuredJsonFormatter:
    """Test suite for the structured JSON log formatter."""

    def test_formatter_produces_valid_json_with_mandatory_fields(self):
        """Verify the log formatter emits valid JSON with all required fields."""
        formatter = StructuredJsonFormatter(service_name="urban-iq-test-service")
        record = logging.LogRecord(
            name="test-logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=25,
            msg="Test log message",
            args=(),
            exc_info=None,
        )
        record.dataset_id = "pune_landsat_20240315"
        record.city = "pune"
        record.stage = "VALIDATION"
        record.execution_id = "exec-test-12345"
        record.status = "SUCCESS"

        formatted = formatter.format(record)
        data = json.loads(formatted)

        assert data["service_name"] == "urban-iq-test-service"
        assert data["dataset_id"] == "pune_landsat_20240315"
        assert data["city"] == "pune"
        assert data["stage"] == "VALIDATION"
        assert data["execution_id"] == "exec-test-12345"
        assert data["status"] == "SUCCESS"
        assert data["level"] == "INFO"
        assert data["message"] == "Test log message"
        assert "timestamp" in data
        assert data["error_message"] is None

    def test_formatter_includes_error_message_and_type_on_failure(self):
        """Verify error information is captured in the JSON payload."""
        formatter = StructuredJsonFormatter(service_name="urban-iq-s3-validator")
        record = logging.LogRecord(
            name="test-logger",
            level=logging.ERROR,
            pathname=__file__,
            lineno=45,
            msg="Validation failed for unsupported file",
            args=(),
            exc_info=None,
        )
        record.dataset_id = "unknown_ds"
        record.city = "delhi"
        record.stage = "VALIDATE_EXTENSION"
        record.execution_id = "exec-err-999"
        record.status = "FAILURE"
        record.error_message = "File extension '.exe' is not supported"
        record.error_type = "ValidationError"

        formatted = formatter.format(record)
        data = json.loads(formatted)

        assert data["status"] == "FAILURE"
        assert data["error_message"] == "File extension '.exe' is not supported"
        assert data["error_type"] == "ValidationError"


class TestSecurityRedaction:
    """Test suite ensuring credentials and secrets are NEVER logged."""

    def test_redact_aws_access_key(self):
        """Verify AWS Access Key IDs (AKIA...) are redacted."""
        text = "Failed to authenticate using key AKIAIOSFODNN7EXAMPLE for user test."
        redacted = redact_sensitive_data(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in redacted
        assert "[REDACTED]" in redacted

    def test_redact_secret_key_in_string(self):
        """Verify secret keys matching common key-value patterns are masked."""
        text = "Config: aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY and region=us-east-1"
        redacted = redact_sensitive_data(text)
        assert "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" not in redacted
        assert "[REDACTED]" in redacted
        assert "region=us-east-1" in redacted

    def test_redact_bearer_token(self):
        """Verify bearer authorization tokens are masked."""
        text = "Request header Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xyz"
        redacted = redact_sensitive_data(text)
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xyz" not in redacted
        assert "[REDACTED]" in redacted

    def test_redact_dict_containing_sensitive_keys(self):
        """Verify dictionary values under sensitive key names are masked."""
        payload = {
            "dataset_id": "ds-1",
            "aws_secret_access_key": "super_secret_aws_key",
            "password": "db_password_123",
            "safe_field": "safe_value",
            "nested": {
                "aws_session_token": "token_abc_123",
                "city": "pune"
            }
        }
        redacted = redact_sensitive_data(payload)
        assert redacted["aws_secret_access_key"] == "[REDACTED]"
        assert redacted["password"] == "[REDACTED]"
        assert redacted["safe_field"] == "safe_value"
        assert redacted["nested"]["aws_session_token"] == "[REDACTED]"
        assert redacted["nested"]["city"] == "pune"

    def test_log_formatter_masks_secrets_in_message(self):
        """Verify the log formatter masks sensitive secrets inside record.msg."""
        formatter = StructuredJsonFormatter(service_name="urban-iq-auth-test")
        record = logging.LogRecord(
            name="auth-logger",
            level=logging.ERROR,
            pathname=__file__,
            lineno=90,
            msg="Auth failed with token Bearer secret_session_token_123456 and key AKIA1111111111111111",
            args=(),
            exc_info=None,
        )
        record.dataset_id = "ds_sec"
        record.city = "pune"
        record.stage = "AUTH"
        record.execution_id = "exec-sec"
        record.status = "FAILURE"

        formatted = formatter.format(record)
        data = json.loads(formatted)

        assert "secret_session_token_123456" not in data["message"]
        assert "AKIA1111111111111111" not in data["message"]
        assert "[REDACTED]" in data["message"]


class TestWorkflowExecutionLogging:
    """Test emission of structured logs during successful and controlled failure workflows."""

    def test_successful_workflow_log_cycle(self, caplog):
        """Simulate a complete successful workflow logging cycle."""
        logger = get_structured_logger("urban-iq-step-functions-runner")
        logger.propagate = True

        # 1. Start execution
        log_event(
            logger=logger,
            level=logging.INFO,
            stage="WORKFLOW_START",
            status="IN_PROGRESS",
            message="Starting workflow execution for Pune Landsat dataset",
            execution_id="exec-success-001",
            dataset_id="pune_landsat_test",
            city="pune",
        )

        # 2. Validation stage
        log_event(
            logger=logger,
            level=logging.INFO,
            stage="VALIDATE_S3_INPUT",
            status="SUCCESS",
            message="S3 object validated: tif extension and correct CRS",
            execution_id="exec-success-001",
            dataset_id="pune_landsat_test",
            city="pune",
            duration_ms=42.5,
        )

        # 3. Processing stage
        log_event(
            logger=logger,
            level=logging.INFO,
            stage="RUN_GEOSPATIAL_PIPELINE",
            status="SUCCESS",
            message="Calculated LST, NDVI, NDBI and hotspot indices",
            execution_id="exec-success-001",
            dataset_id="pune_landsat_test",
            city="pune",
            duration_ms=1250.0,
        )

        # 4. Completion
        log_event(
            logger=logger,
            level=logging.INFO,
            stage="WORKFLOW_COMPLETE",
            status="SUCCESS",
            message="Step Functions workflow completed successfully",
            execution_id="exec-success-001",
            dataset_id="pune_landsat_test",
            city="pune",
        )

        # Verify emitted records
        success_records = [r for r in caplog.records if getattr(r, "execution_id", None) == "exec-success-001"]
        assert len(success_records) == 4
        assert success_records[0].stage == "WORKFLOW_START"
        assert success_records[1].stage == "VALIDATE_S3_INPUT"
        assert success_records[2].stage == "RUN_GEOSPATIAL_PIPELINE"
        assert success_records[3].stage == "WORKFLOW_COMPLETE"
        assert all(r.status in ["IN_PROGRESS", "SUCCESS"] for r in success_records)

    def test_controlled_failure_workflow_log_cycle(self, caplog):
        """Simulate a controlled failure workflow logging cycle."""
        logger = get_structured_logger("urban-iq-step-functions-runner")
        logger.propagate = True

        # 1. Start execution
        log_event(
            logger=logger,
            level=logging.INFO,
            stage="WORKFLOW_START",
            status="IN_PROGRESS",
            message="Starting workflow execution for invalid dataset",
            execution_id="exec-fail-002",
            dataset_id="corrupt_dataset_002",
            city="mumbai",
        )

        # 2. Validation failure
        log_event(
            logger=logger,
            level=logging.ERROR,
            stage="VALIDATE_S3_INPUT",
            status="FAILURE",
            message="Dataset validation rejected: unsupported file format",
            execution_id="exec-fail-002",
            dataset_id="corrupt_dataset_002",
            city="mumbai",
            error_message="Unsupported file extension '.exe'",
            error_type="ValidationError",
            duration_ms=18.2,
        )

        # 3. Workflow failure recorded
        log_event(
            logger=logger,
            level=logging.ERROR,
            stage="WORKFLOW_FAILED",
            status="FAILURE",
            message="Workflow halted due to validation failure",
            execution_id="exec-fail-002",
            dataset_id="corrupt_dataset_002",
            city="mumbai",
            error_message="Validation step failed",
            error_type="StepExecutionError",
        )

        failure_records = [r for r in caplog.records if getattr(r, "execution_id", None) == "exec-fail-002"]
        assert len(failure_records) == 3
        assert failure_records[1].status == "FAILURE"
        assert failure_records[1].error_type == "ValidationError"
        assert failure_records[2].status == "FAILURE"
        assert failure_records[2].stage == "WORKFLOW_FAILED"


class TestCloudWatchConfigSchema:
    """Verify log group configurations, metric definitions and alarm specifications."""

    def test_log_groups_retention_is_bounded(self):
        """Ensure all log groups have cost-effective, bounded retention (14 or 30 days, not indefinite)."""
        for lg in CLOUDWATCH_LOG_GROUPS:
            assert "log_group_name" in lg
            assert "retention_days" in lg
            assert lg["retention_days"] in [14, 30], "Log retention must be 14 or 30 days to avoid high costs"

    def test_essential_alarms_definitions(self):
        """Ensure the minimal set of essential alarms is defined without costly custom metric inflation."""
        alarm_names = [a["alarm_name"] for a in CLOUDWATCH_ALARMS]
        assert "UrbanIQ-Lambda-Validator-Errors" in alarm_names
        assert "UrbanIQ-Lambda-Runner-Errors" in alarm_names
        assert "UrbanIQ-StepFunctions-ExecutionsFailed" in alarm_names
        assert "UrbanIQ-Pipeline-HighDuration" in alarm_names

        for alarm in CLOUDWATCH_ALARMS:
            assert "metric_name" in alarm
            assert "namespace" in alarm
            assert "threshold" in alarm
            assert alarm["namespace"] in ["AWS/Lambda", "AWS/States"]
