"""
Amazon CloudWatch Monitoring & Structured JSON Logging for Urban-IQ.

Provides:
- Standardized, machine-readable structured JSON logging.
- Mandatory schema fields:
    * timestamp (ISO 8601 UTC)
    * service_name
    * dataset_id
    * city
    * stage
    * execution_id
    * status
    * error_message (if applicable)
- Automatic security redaction to prevent accidental credential leakage.
- Cost-controlled CloudWatch log group definitions with finite retention (14-30 days).
- Essential, cost-optimized CloudWatch metric & alarm specifications.
- Integration utilities for Lambda handlers, Step Functions, and geospatial processing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, Optional

# ============================================================================
# Security: Credential & Secret Redaction
# ============================================================================

SENSITIVE_KEY_PATTERNS = re.compile(
    r"(?i)(password|secret|token|api_key|access_key|authorization|bearer|credential|session_token|private_key)"
)

SENSITIVE_VALUE_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),                         # AWS Access Key ID
    re.compile(r"(?i)aws_secret_access_key\s*=\s*[^\s]+"),    # AWS Secret Key string
    re.compile(r"(?i)aws_session_token\s*=\s*[^\s]+"),        # AWS Session Token string
    re.compile(r"(?i)bearer\s+[a-zA-Z0-9_\-\.]+"),            # Bearer token
]


def redact_sensitive_data(val: Any) -> Any:
    """Recursively redacts sensitive keys and values from logging payloads."""
    if isinstance(val, dict):
        clean = {}
        for k, v in val.items():
            if SENSITIVE_KEY_PATTERNS.search(str(k)):
                clean[k] = "[REDACTED]"
            else:
                clean[k] = redact_sensitive_data(v)
        return clean
    elif isinstance(val, (list, tuple)):
        return [redact_sensitive_data(item) for item in val]
    elif isinstance(val, str):
        masked = val
        for pat in SENSITIVE_VALUE_PATTERNS:
            masked = pat.sub("[REDACTED]", masked)
        return masked
    return val


# ============================================================================
# Structured JSON Formatter
# ============================================================================

class StructuredJsonFormatter(logging.Formatter):
    """
    Standardized JSON Formatter enforcing the Urban-IQ monitoring schema:
    - timestamp (ISO 8601 UTC)
    - service_name
    - dataset_id
    - city
    - stage
    - execution_id
    - status
    - error_message (if applicable)
    """

    def __init__(
        self,
        default_service_name: Optional[str] = None,
        service_name: Optional[str] = None,
    ):
        super().__init__()
        self.default_service_name = service_name or default_service_name or "urban-iq-core"

    def format(self, record: logging.LogRecord) -> str:
        # 1. Base Timestamp
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()

        # 2. Extract context attributes (passed via logger extra or record attributes)
        service_name = getattr(record, "service_name", None) or self.default_service_name
        dataset_id = getattr(record, "dataset_id", None)
        city = getattr(record, "city", None)
        stage = getattr(record, "stage", None) or "PROCESSING"
        execution_id = getattr(record, "execution_id", None)
        status = getattr(record, "status", None)

        if not status:
            if record.levelno >= logging.ERROR:
                status = "FAILURE"
            elif record.levelno == logging.WARNING:
                status = "WARNING"
            else:
                status = "IN_PROGRESS"

        # 3. Extract Message & Error Info
        msg = record.getMessage()
        error_message = getattr(record, "error_message", None)
        error_type = getattr(record, "error_type", None)

        if record.exc_info:
            exc_type, exc_val, exc_tb = record.exc_info
            if exc_val and not error_message:
                error_message = str(exc_val)
            if exc_type and not error_type:
                error_type = exc_type.__name__
            status = "FAILURE"

        duration_ms = getattr(record, "duration_ms", None)

        # 4. Construct payload adhering to the required schema
        log_payload: Dict[str, Any] = {
            "timestamp": timestamp,
            "service_name": service_name,
            "dataset_id": dataset_id,
            "city": city.lower() if isinstance(city, str) else None,
            "stage": stage.upper() if isinstance(stage, str) else stage,
            "execution_id": execution_id,
            "status": status.upper() if isinstance(status, str) else status,
            "level": record.levelname,
            "message": redact_sensitive_data(msg),
            "error_message": redact_sensitive_data(str(error_message)) if error_message else None,
        }
        if error_type:
            log_payload["error_type"] = error_type
        if duration_ms is not None:
            try:
                log_payload["duration_ms"] = round(float(duration_ms), 2)
            except Exception:
                pass

        # Include custom extra metadata if present
        extra_meta = getattr(record, "metadata", None)
        if extra_meta and isinstance(extra_meta, dict):
            log_payload["metadata"] = redact_sensitive_data(extra_meta)

        return json.dumps(log_payload, default=str)


# ============================================================================
# Logger Factory & Helper
# ============================================================================

def get_structured_logger(
    service_name: str = "urban-iq-core",
    level: Optional[str] = None,
) -> logging.Logger:
    """
    Returns a configured Logger equipped with StructuredJsonFormatter.
    """
    logger_name = f"urban_heat.{service_name}"
    log = logging.getLogger(logger_name)
    log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log.setLevel(getattr(logging, log_level, logging.INFO))

    # Avoid duplicate handlers
    if not any(isinstance(h.formatter, StructuredJsonFormatter) for h in log.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter(default_service_name=service_name))
        log.addHandler(handler)
        log.propagate = False

    return log


def log_event(
    logger_inst: Optional[logging.Logger] = None,
    service_name: Optional[str] = None,
    stage: str = "PROCESSING",
    status: str = "IN_PROGRESS",
    message: str = "",
    city: Optional[str] = None,
    dataset_id: Optional[str] = None,
    execution_id: Optional[str] = None,
    error: Optional[Any] = None,
    error_message: Optional[str] = None,
    error_type: Optional[str] = None,
    duration_ms: Optional[float] = None,
    level: Any = "INFO",
    logger: Optional[logging.Logger] = None,
    **extra_kwargs: Any,
) -> None:
    """
    Structured logging helper function ensuring all required fields are emitted.
    """
    target_logger = logger_inst or logger or logging.getLogger("urban_heat.urban-iq-core")
    resolved_service = (
        service_name
        or getattr(target_logger, "name", "urban-iq-core").replace("urban_heat.", "")
    )

    extra_fields = {
        "service_name": resolved_service,
        "stage": stage,
        "status": status,
        "city": city,
        "dataset_id": dataset_id,
        "execution_id": execution_id,
        "duration_ms": duration_ms,
        "error_message": error_message,
        "error_type": error_type,
        "metadata": extra_kwargs.get("metadata"),
    }

    if error:
        extra_fields["error_message"] = str(error)
        extra_fields["error_type"] = type(error).__name__ if isinstance(error, Exception) else "Error"

    if isinstance(level, int):
        level_name = logging.getLevelName(level).lower()
    else:
        level_name = str(level).lower()

    log_fn = getattr(target_logger, level_name, target_logger.info)
    exc_info = error if isinstance(error, Exception) else None
    log_fn(message, extra=extra_fields, exc_info=exc_info)


# ============================================================================
# CloudWatch Log Groups & Alarms Configuration
# ============================================================================

CLOUDWATCH_LOG_GROUPS = [
    {
        "log_group_name": "/aws/lambda/urban-iq-s3-validator",
        "retention_days": 14,
        "description": "Validation and registration logs for incoming S3 satellite uploads.",
    },
    {
        "log_group_name": "/aws/lambda/urban-iq-pipeline-runner",
        "retention_days": 14,
        "description": "Geospatial calculation runner logs (LST, NDVI, NDBI).",
    },
    {
        "log_group_name": "/aws/vendedlogs/states/urban-iq-pipeline",
        "retention_days": 30,
        "description": "Step Functions Standard Workflow execution audit history.",
    },
    {
        "log_group_name": "/urban-iq/application",
        "retention_days": 14,
        "description": "FastAPI backend and CLI data pipeline logs.",
    },
]

CLOUDWATCH_ALARMS = [
    {
        "alarm_name": "UrbanIQ-Lambda-Validator-Errors",
        "metric_name": "Errors",
        "namespace": "AWS/Lambda",
        "dimensions": [{"Name": "FunctionName", "Value": "urban-iq-s3-validator"}],
        "statistic": "Sum",
        "period": 300,
        "evaluation_periods": 1,
        "threshold": 1.0,
        "comparison_operator": "GreaterThanOrEqualToThreshold",
        "description": "Triggered when urban-iq-s3-validator Lambda incurs 1 or more runtime errors in a 5-minute window.",
    },
    {
        "alarm_name": "UrbanIQ-Lambda-Runner-Errors",
        "metric_name": "Errors",
        "namespace": "AWS/Lambda",
        "dimensions": [{"Name": "FunctionName", "Value": "urban-iq-pipeline-runner"}],
        "statistic": "Sum",
        "period": 300,
        "evaluation_periods": 1,
        "threshold": 1.0,
        "comparison_operator": "GreaterThanOrEqualToThreshold",
        "description": "Triggered when urban-iq-pipeline-runner encounters execution failures.",
    },
    {
        "alarm_name": "UrbanIQ-StepFunctions-ExecutionsFailed",
        "metric_name": "ExecutionsFailed",
        "namespace": "AWS/States",
        "dimensions": [{"Name": "StateMachineArn", "Value": "${StateMachineArn}"}],
        "statistic": "Sum",
        "period": 300,
        "evaluation_periods": 1,
        "threshold": 1.0,
        "comparison_operator": "GreaterThanOrEqualToThreshold",
        "description": "Triggered when any Step Functions pipeline execution enters a terminal FAILED state.",
    },
    {
        "alarm_name": "UrbanIQ-Pipeline-HighDuration",
        "metric_name": "Duration",
        "namespace": "AWS/Lambda",
        "dimensions": [{"Name": "FunctionName", "Value": "urban-iq-pipeline-runner"}],
        "statistic": "Average",
        "period": 300,
        "evaluation_periods": 1,
        "threshold": 25000.0,  # 25 seconds in milliseconds
        "comparison_operator": "GreaterThanThreshold",
        "description": "Triggered when average pipeline execution duration exceeds 25 seconds.",
    },
]
