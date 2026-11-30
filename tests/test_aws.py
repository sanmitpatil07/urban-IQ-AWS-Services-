"""
Unit tests for AWS configuration and authentication module (urban_heat.aws).
Tests:
- AWS CLI Profile-based authentication
- IAM Role-based authentication (AssumeRole)
- Configurable AWS_REGION and fallback behavior
- Credential validation before service calls
- Clear error handling for missing credentials, expired tokens, and missing permissions
- Prevention of hardcoded secrets
- Integration with FastAPI /aws/status endpoint
"""

import os
from unittest.mock import MagicMock, patch

import botocore.exceptions
import pytest
from fastapi.testclient import TestClient

from urban_heat.aws import (
    DEFAULT_AWS_REGION,
    AWSAuthenticationError,
    AWSConfig,
    AWSConfigurationError,
    AWSCredentialsExpiredError,
    AWSCredentialsMissingError,
    AWSManager,
    AWSMissingPermissionsError,
    get_aws_manager,
)
from backend.main import app


# ============================================================================
# 1. Configuration & Region Tests
# ============================================================================

def test_default_aws_config(monkeypatch):
    """Test default configuration when no environment variables are set."""
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_ROLE_ARN", raising=False)

    config = AWSConfig.from_env()
    assert config.region_name == DEFAULT_AWS_REGION
    assert config.profile_name is None
    assert config.role_arn is None
    assert config.role_session_name == "urban-iq-session"
    assert config.endpoint_url is None

    # Ensure no hardcoded access keys are part of AWSConfig attributes
    assert not hasattr(config, "aws_access_key_id")
    assert not hasattr(config, "aws_secret_access_key")


def test_configurable_aws_region_env(monkeypatch):
    """Test custom AWS_REGION from environment variable."""
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    config = AWSConfig.from_env()
    assert config.region_name == "us-west-2"


def test_configurable_aws_region_fallback_env(monkeypatch):
    """Test AWS_DEFAULT_REGION fallback when AWS_REGION is unset."""
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")

    config = AWSConfig.from_env()
    assert config.region_name == "eu-central-1"


def test_config_explicit_overrides():
    """Test explicit overrides in from_env factory."""
    config = AWSConfig.from_env(
        region_name="ap-southeast-1",
        profile_name="production-profile",
        role_arn="arn:aws:iam::123456789012:role/CustomRole",
    )
    assert config.region_name == "ap-southeast-1"
    assert config.profile_name == "production-profile"
    assert config.role_arn == "arn:aws:iam::123456789012:role/CustomRole"


# ============================================================================
# 2. Profile-Based Authentication Tests
# ============================================================================

def test_profile_based_authentication(monkeypatch):
    """Test that specifying profile_name configures boto3.Session with the profile."""
    monkeypatch.setenv("AWS_PROFILE", "urban-iq-dev")
    config = AWSConfig.from_env()

    with patch("boto3.Session") as mock_session_cls:
        mock_session_instance = MagicMock()
        mock_session_cls.return_value = mock_session_instance

        manager = AWSManager(config=config)
        session = manager.get_session()

        mock_session_cls.assert_called_once_with(
            profile_name="urban-iq-dev",
            region_name=config.region_name,
        )
        assert session == mock_session_instance


def test_profile_not_found_raises_clear_error():
    """Test that a missing profile yields a clear, actionable error message."""
    config = AWSConfig(profile_name="non-existent-profile")

    with patch("boto3.Session", side_effect=botocore.exceptions.ProfileNotFound(profile="non-existent-profile")):
        manager = AWSManager(config=config)
        with pytest.raises(AWSConfigurationError) as exc_info:
            manager.get_session()

        err_msg = str(exc_info.value)
        assert "AWS CLI profile 'non-existent-profile' was not found" in err_msg
        assert "aws configure --profile" in err_msg


# ============================================================================
# 3. IAM Role-Based Authentication Tests
# ============================================================================

def test_iam_role_based_authentication():
    """Test assuming an IAM role via STS when role_arn is configured."""
    role_arn = "arn:aws:iam::123456789012:role/UrbanIQExecutionRole"
    config = AWSConfig(
        role_arn=role_arn,
        role_session_name="test-session",
        region_name="ap-south-1",
    )

    with patch("boto3.Session") as mock_session_cls:
        base_session = MagicMock()
        mock_sts = MagicMock()
        base_session.client.return_value = mock_sts

        # Return mock temporary credentials from STS assume_role
        mock_sts.assume_role.return_value = {
            "Credentials": {
                "AccessKeyId": "ASIA_MOCK_KEY",
                "SecretAccessKey": "MOCK_SECRET",
                "SessionToken": "MOCK_TOKEN",
            }
        }

        assumed_session = MagicMock()
        # Second call to boto3.Session creates the assumed-role session
        mock_session_cls.side_effect = [base_session, assumed_session]

        manager = AWSManager(config=config)
        session = manager.get_session()

        # Verify STS assume_role was called with the right role ARN
        mock_sts.assume_role.assert_called_once_with(
            RoleArn=role_arn,
            RoleSessionName="test-session",
        )
        assert session == assumed_session


def test_iam_role_access_denied_raises_clear_error():
    """Test clear error message when IAM role assumption fails with AccessDenied."""
    role_arn = "arn:aws:iam::123456789012:role/RestrictedRole"
    config = AWSConfig(role_arn=role_arn)

    with patch("boto3.Session") as mock_session_cls:
        base_session = MagicMock()
        mock_sts = MagicMock()
        base_session.client.return_value = mock_sts

        error_response = {
            "Error": {
                "Code": "AccessDenied",
                "Message": "User is not authorized to perform sts:AssumeRole",
            }
        }
        mock_sts.assume_role.side_effect = botocore.exceptions.ClientError(
            error_response, "AssumeRole"
        )
        mock_session_cls.return_value = base_session

        manager = AWSManager(config=config)
        with pytest.raises(AWSMissingPermissionsError) as exc_info:
            manager.get_session()

        err_msg = str(exc_info.value)
        assert "Access Denied assuming IAM role" in err_msg
        assert "sts:AssumeRole permissions" in err_msg


# ============================================================================
# 4. Credential Validation & Error Handling Tests
# ============================================================================

def test_validate_credentials_success():
    """Test successful STS credential validation returning identity details."""
    manager = AWSManager()

    with patch.object(manager, "get_session") as mock_get_session:
        mock_session = MagicMock()
        mock_sts = MagicMock()
        mock_session.client.return_value = mock_sts

        mock_sts.get_caller_identity.return_value = {
            "UserId": "AROA123456789:session",
            "Account": "123456789012",
            "Arn": "arn:aws:sts::123456789012:assumed-role/UrbanIQRole/session",
        }
        mock_get_session.return_value = mock_session

        identity = manager.validate_credentials()
        assert identity["account"] == "123456789012"
        assert identity["arn"] == "arn:aws:sts::123456789012:assumed-role/UrbanIQRole/session"
        assert identity["status"] == "valid"


def test_validate_credentials_missing_error():
    """Test clear error when credentials are not found."""
    manager = AWSManager()

    with patch.object(manager, "get_session") as mock_get_session:
        mock_session = MagicMock()
        mock_sts = MagicMock()
        mock_session.client.return_value = mock_sts

        mock_sts.get_caller_identity.side_effect = botocore.exceptions.NoCredentialsError()
        mock_get_session.return_value = mock_session

        with pytest.raises(AWSCredentialsMissingError) as exc_info:
            manager.validate_credentials()

        err_msg = str(exc_info.value)
        assert "No AWS credentials found" in err_msg
        assert "aws configure" in err_msg


def test_validate_credentials_expired_error():
    """Test clear error message when session token is expired."""
    manager = AWSManager()

    with patch.object(manager, "get_session") as mock_get_session:
        mock_session = MagicMock()
        mock_sts = MagicMock()
        mock_session.client.return_value = mock_sts

        error_response = {
            "Error": {
                "Code": "ExpiredToken",
                "Message": "The security token included in the request is expired",
            }
        }
        mock_sts.get_caller_identity.side_effect = botocore.exceptions.ClientError(
            error_response, "GetCallerIdentity"
        )
        mock_get_session.return_value = mock_session

        with pytest.raises(AWSCredentialsExpiredError) as exc_info:
            manager.validate_credentials()

        err_msg = str(exc_info.value)
        assert "expired" in err_msg.lower()
        assert "refresh your temporary credentials" in err_msg.lower()


def test_validate_credentials_missing_permissions():
    """Test clear error message when IAM permission is denied on STS."""
    manager = AWSManager()

    with patch.object(manager, "get_session") as mock_get_session:
        mock_session = MagicMock()
        mock_sts = MagicMock()
        mock_session.client.return_value = mock_sts

        error_response = {
            "Error": {
                "Code": "AccessDenied",
                "Message": "User is not authorized to call sts:GetCallerIdentity",
            }
        }
        mock_sts.get_caller_identity.side_effect = botocore.exceptions.ClientError(
            error_response, "GetCallerIdentity"
        )
        mock_get_session.return_value = mock_session

        with pytest.raises(AWSMissingPermissionsError) as exc_info:
            manager.validate_credentials()

        err_msg = str(exc_info.value)
        assert "AWS Authorization failed calling sts:GetCallerIdentity" in err_msg
        assert "IAM policy" in err_msg


# ============================================================================
# 5. Client Creation & Pre-validation Tests
# ============================================================================

def test_get_client_validates_credentials_by_default():
    """Test that get_client validates credentials with STS before returning client."""
    manager = AWSManager()

    with patch.object(manager, "validate_credentials") as mock_validate:
        with patch.object(manager, "get_session") as mock_get_session:
            mock_session = MagicMock()
            mock_client = MagicMock()
            mock_session.client.return_value = mock_client
            mock_get_session.return_value = mock_session

            client = manager.get_client("s3")

            mock_validate.assert_called_once()
            mock_session.client.assert_called_once()
            assert client == mock_client


def test_get_client_skip_validation():
    """Test that get_client can skip pre-validation when validate=False."""
    manager = AWSManager()

    with patch.object(manager, "validate_credentials") as mock_validate:
        with patch.object(manager, "get_session") as mock_get_session:
            mock_session = MagicMock()
            mock_client = MagicMock()
            mock_session.client.return_value = mock_client
            mock_get_session.return_value = mock_session

            client = manager.get_client("s3", validate=False)

            mock_validate.assert_not_called()
            assert client == mock_client


# ============================================================================
# 6. Security & Hardcoded Secrets Prevention Tests
# ============================================================================

def test_no_hardcoded_aws_secrets_in_repo():
    """Inspect aws.py to guarantee no static AWS secrets or keys are hardcoded."""
    aws_file_path = os.path.join(
        os.path.dirname(__file__), "..", "src", "urban_heat", "aws.py"
    )
    with open(aws_file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # AWS Access Key IDs generally begin with AKIA (or ASIA for temporary, but never static in code)
    assert "AKIA" not in content
    # No hardcoded aws_secret_access_key string assignment
    assert "aws_secret_access_key = \"" not in content
    assert "aws_secret_access_key = '" not in content


# ============================================================================
# 7. FastAPI Integration Endpoint Tests (/aws/status)
# ============================================================================

def test_fastapi_aws_status_authenticated():
    """Test /aws/status endpoint when AWS is successfully authenticated."""
    client = TestClient(app)

    with patch("urban_heat.aws.AWSManager.validate_credentials") as mock_val:
        mock_val.return_value = {
            "account": "111222333444",
            "arn": "arn:aws:iam::111222333444:role/UrbanIQExecutionRole",
            "user_id": "AROAEXAMPLE",
            "region": "ap-south-1",
            "status": "valid",
        }

        response = client.get("/aws/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "authenticated"
        assert data["region"] == "ap-south-1"
        assert data["identity"]["account"] == "111222333444"


def test_fastapi_aws_status_unauthenticated():
    """Test /aws/status endpoint returns clean unauthenticated status without crashing."""
    client = TestClient(app)

    with patch(
        "urban_heat.aws.AWSManager.validate_credentials",
        side_effect=AWSCredentialsMissingError("No AWS credentials found."),
    ):
        response = client.get("/aws/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unauthenticated"
        assert data["error_type"] == "missing_credentials"
        assert "No AWS credentials found" in data["detail"]


def test_existing_endpoints_preserved():
    """Verify that existing application endpoints (/health, /ready, /cities) continue working."""
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"

    cities_resp = client.get("/cities")
    assert cities_resp.status_code == 200
    assert "cities" in cities_resp.json()
