"""
AWS Configuration & Authentication Module for Urban-IQ.

Provides secure, reusable authentication using Boto3 supporting:
- AWS CLI named profiles (AWS_PROFILE or explicit config)
- IAM Roles (EC2 instance profiles, ECS task roles, EKS IRSA, or STS assume-role)
- Standard environment credentials (without hardcoding secrets)
- Configurable AWS_REGION (fallback to default: ap-south-1)
- Explicit credential validation prior to service calls
- Clear, actionable error messaging for expired tokens, missing permissions, and configuration errors.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import boto3
import botocore.exceptions
from botocore.config import Config

logger = logging.getLogger("urban_heat.aws")


# ============================================================================
# Custom Exceptions with Clear Error Messages
# ============================================================================

class AWSAuthenticationError(Exception):
    """Base exception for AWS authentication and authorization failures."""
    pass


class AWSCredentialsMissingError(AWSAuthenticationError):
    """Raised when no valid AWS credentials can be discovered."""
    pass


class AWSCredentialsExpiredError(AWSAuthenticationError):
    """Raised when AWS temporary session credentials or tokens have expired."""
    pass


class AWSMissingPermissionsError(AWSAuthenticationError):
    """Raised when the authenticated entity lacks necessary IAM permissions."""
    pass


class AWSConfigurationError(AWSAuthenticationError):
    """Raised when AWS configuration parameters (region, profile, ARN) are invalid."""
    pass


# ============================================================================
# AWS Configuration Data Model
# ============================================================================

DEFAULT_AWS_REGION = "ap-south-1"  # Asia Pacific (Mumbai) — primary region for Indian Metros


@dataclass
class AWSConfig:
    """
    Reusable AWS Configuration container.

    Security note: Does NOT accept or store static access keys or secret keys.
    Credentials must be resolved securely via AWS CLI profiles, IAM Roles, or environment.
    """
    region_name: str = field(
        default_factory=lambda: os.getenv(
            "AWS_REGION", os.getenv("AWS_DEFAULT_REGION", DEFAULT_AWS_REGION)
        )
    )
    profile_name: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_PROFILE") or None
    )
    role_arn: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_ROLE_ARN") or None
    )
    role_session_name: str = field(
        default_factory=lambda: os.getenv("AWS_ROLE_SESSION_NAME", "urban-iq-session")
    )
    external_id: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_ROLE_EXTERNAL_ID") or None
    )
    endpoint_url: Optional[str] = field(
        default_factory=lambda: os.getenv("AWS_ENDPOINT_URL") or None
    )
    connect_timeout: int = 5
    read_timeout: int = 10
    max_attempts: int = 3

    @classmethod
    def from_env(cls, **overrides) -> "AWSConfig":
        """Factory method building configuration from environment with optional overrides."""
        cfg = cls()
        for k, v in overrides.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
        return cfg


# ============================================================================
# AWS Manager Class
# ============================================================================

class AWSManager:
    """
    Manages Boto3 sessions, client creation, credential validation, and role assumption.
    Enforces security best practices and credential validation before service calls.
    """
    def __init__(self, config: Optional[AWSConfig] = None):
        self.config = config or AWSConfig.from_env()
        self._session: Optional[boto3.Session] = None
        self._cached_identity: Optional[Dict[str, Any]] = None

    def get_session(self, force_refresh: bool = False) -> boto3.Session:
        """
        Creates and returns an active boto3.Session.
        Supports AWS CLI profiles and IAM Role assumption via STS.
        """
        if self._session is not None and not force_refresh:
            return self._session

        try:
            # 1. Base session with profile or standard credentials chain
            session_kwargs: Dict[str, Any] = {"region_name": self.config.region_name}
            if self.config.profile_name:
                session_kwargs["profile_name"] = self.config.profile_name

            base_session = boto3.Session(**session_kwargs)

            # 2. If IAM Role ARN is configured, assume the role via STS
            if self.config.role_arn:
                sts_kwargs: Dict[str, Any] = {
                    "region_name": self.config.region_name,
                }
                if self.config.endpoint_url:
                    sts_kwargs["endpoint_url"] = self.config.endpoint_url

                sts_client = base_session.client("sts", **sts_kwargs)

                assume_role_kwargs: Dict[str, Any] = {
                    "RoleArn": self.config.role_arn,
                    "RoleSessionName": self.config.role_session_name,
                }
                if self.config.external_id:
                    assume_role_kwargs["ExternalId"] = self.config.external_id

                try:
                    response = sts_client.assume_role(**assume_role_kwargs)
                    creds = response["Credentials"]

                    self._session = boto3.Session(
                        aws_access_key_id=creds["AccessKeyId"],
                        aws_secret_access_key=creds["SecretAccessKey"],
                        aws_session_token=creds["SessionToken"],
                        region_name=self.config.region_name,
                    )
                    logger.info(
                        "Assumed IAM role '%s' successfully (session: %s)",
                        self.config.role_arn,
                        self.config.role_session_name,
                    )
                except botocore.exceptions.ClientError as err:
                    code = err.response.get("Error", {}).get("Code", "")
                    msg = err.response.get("Error", {}).get("Message", str(err))
                    if code in ("AccessDenied", "UnauthorizedOperation"):
                        raise AWSMissingPermissionsError(
                            f"Access Denied assuming IAM role '{self.config.role_arn}': {msg}. "
                            f"Verify that trust relationships and sts:AssumeRole permissions are configured."
                        ) from err
                    elif code in ("ExpiredToken", "RequestExpired"):
                        raise AWSCredentialsExpiredError(
                            f"Base credentials expired while attempting to assume role '{self.config.role_arn}': {msg}"
                        ) from err
                    raise AWSAuthenticationError(
                        f"Failed to assume IAM role '{self.config.role_arn}': [{code}] {msg}"
                    ) from err
            else:
                self._session = base_session

            return self._session

        except botocore.exceptions.ProfileNotFound as err:
            raise AWSConfigurationError(
                f"AWS CLI profile '{self.config.profile_name}' was not found in ~/.aws/credentials or ~/.aws/config. "
                f"Run 'aws configure --profile {self.config.profile_name}' or check AWS_PROFILE."
            ) from err
        except (AWSAuthenticationError, AWSConfigurationError):
            raise
        except Exception as err:
            raise AWSAuthenticationError(f"Failed to initialize AWS session: {err}") from err

    def validate_credentials(self) -> Dict[str, Any]:
        """
        Validates that credentials exist, are non-expired, and capable of calling AWS STS.
        Returns a dict containing identity details (UserId, Account, Arn, Region).
        """
        session = self.get_session()

        sts_kwargs: Dict[str, Any] = {
            "region_name": self.config.region_name,
            "config": Config(
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
                retries={"max_attempts": self.config.max_attempts},
            ),
        }
        if self.config.endpoint_url:
            sts_kwargs["endpoint_url"] = self.config.endpoint_url

        try:
            sts_client = session.client("sts", **sts_kwargs)
            identity = sts_client.get_caller_identity()

            result = {
                "account": identity.get("Account"),
                "arn": identity.get("Arn"),
                "user_id": identity.get("UserId"),
                "region": self.config.region_name,
                "profile": self.config.profile_name,
                "role_arn": self.config.role_arn,
                "status": "valid",
            }
            self._cached_identity = result
            logger.info("AWS Credentials validated successfully: %s", result["arn"])
            return result

        except botocore.exceptions.NoCredentialsError as err:
            raise AWSCredentialsMissingError(
                "No AWS credentials found. Please configure an AWS CLI profile ('aws configure'), "
                "run within an authorized IAM role (EC2/ECS/EKS), or set AWS authentication environment variables."
            ) from err
        except botocore.exceptions.PartialCredentialsError as err:
            raise AWSCredentialsMissingError(
                f"Incomplete AWS credentials configuration: {err}. Please verify your credentials."
            ) from err
        except botocore.exceptions.ClientError as err:
            code = err.response.get("Error", {}).get("Code", "")
            msg = err.response.get("Error", {}).get("Message", str(err))

            if code in ("ExpiredToken", "RequestExpired", "TokenRefreshRequired"):
                raise AWSCredentialsExpiredError(
                    f"AWS security token or temporary session credentials have expired: {msg}. "
                    "Please refresh your temporary credentials or re-authenticate."
                ) from err
            elif code in ("AccessDenied", "UnauthorizedOperation", "InvalidClientTokenId"):
                raise AWSMissingPermissionsError(
                    f"AWS Authorization failed calling sts:GetCallerIdentity: [{code}] {msg}. "
                    "Verify your IAM policy and credential permissions."
                ) from err
            raise AWSAuthenticationError(
                f"AWS STS validation error [{code}]: {msg}"
            ) from err
        except botocore.exceptions.EndpointConnectionError as err:
            raise AWSAuthenticationError(
                f"Could not connect to AWS STS in region '{self.config.region_name}': {err}. "
                "Verify network connectivity and AWS_REGION."
            ) from err
        except Exception as err:
            raise AWSAuthenticationError(f"Unexpected error validating AWS credentials: {err}") from err

    def get_client(self, service_name: str, validate: bool = True, **kwargs) -> Any:
        """
        Creates and returns a Boto3 service client with credential validation and timeouts.
        
        Parameters:
        -----------
        service_name : str
            AWS service (e.g. 's3', 'sts', 'sns', 'sqs', 'secretsmanager')
        validate : bool
            Whether to validate credentials with STS before returning client (default: True).
        """
        if validate:
            self.validate_credentials()

        session = self.get_session()

        client_kwargs: Dict[str, Any] = {
            "region_name": self.config.region_name,
            "config": Config(
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
                retries={"max_attempts": self.config.max_attempts},
            ),
        }
        if self.config.endpoint_url:
            client_kwargs["endpoint_url"] = self.config.endpoint_url

        client_kwargs.update(kwargs)

        try:
            return session.client(service_name, **client_kwargs)
        except Exception as err:
            raise AWSAuthenticationError(f"Failed to create AWS client for '{service_name}': {err}") from err

    def get_resource(self, service_name: str, validate: bool = True, **kwargs) -> Any:
        """
        Creates and returns a Boto3 service resource with credential validation.
        """
        if validate:
            self.validate_credentials()

        session = self.get_session()

        resource_kwargs: Dict[str, Any] = {
            "region_name": self.config.region_name,
            "config": Config(
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
                retries={"max_attempts": self.config.max_attempts},
            ),
        }
        if self.config.endpoint_url:
            resource_kwargs["endpoint_url"] = self.config.endpoint_url

        resource_kwargs.update(kwargs)

        try:
            return session.resource(service_name, **resource_kwargs)
        except Exception as err:
            raise AWSAuthenticationError(f"Failed to create AWS resource for '{service_name}': {err}") from err


# ============================================================================
# Global / Singleton Helper
# ============================================================================

_DEFAULT_MANAGER: Optional[AWSManager] = None


def get_aws_manager(config: Optional[AWSConfig] = None, refresh: bool = False) -> AWSManager:
    """
    Returns a shared AWSManager instance, or creates a new one if config is provided or refresh is requested.
    """
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None or refresh or config is not None:
        _DEFAULT_MANAGER = AWSManager(config=config)
    return _DEFAULT_MANAGER
