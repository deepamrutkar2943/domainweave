"""JWT and OIDC token validation backed by PyJWT.

Design rules:
- Uses established cryptography via PyJWT (RS256/ES256/JWKS/HS256); never
  implements custom token signing or signature parsing.
- Rejects 'none' algorithm, expired tokens, mismatched issuer/audience,
  missing 'sub', and missing tenant claims (when enabled).
- Never falls back to unverified JWT payloads.
"""

from __future__ import annotations

from typing import Any

import jwt
from jwt import PyJWKClient
from jwt.exceptions import (
    ExpiredSignatureError,
    InvalidAudienceError,
    InvalidIssuerError,
    InvalidTokenError,
    PyJWKClientError,
)

from domainweave.core.config import AppSettings
from domainweave.core.exceptions import AuthenticationError
from domainweave.tools.policy import ExecutionPrincipal


class JWTAuthenticator:
    """Validates bearer JWTs and produces trusted ExecutionPrincipal objects."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._jwk_client: PyJWKClient | None = (
            PyJWKClient(settings.auth_jwks_url) if settings.auth_jwks_url else None
        )

    def authenticate(self, token: str) -> ExecutionPrincipal:
        """Verify a raw JWT string and extract an authenticated ExecutionPrincipal.

        Raises:
            AuthenticationError: If signature, expiry, issuer, audience, or
                required identity/tenant claims fail validation.
        """
        cleaned_token = token.strip()
        if not cleaned_token:
            raise AuthenticationError("Bearer token must not be empty")

        signing_key = self._resolve_signing_key(cleaned_token)
        algorithms = self._allowed_algorithms()

        decode_kwargs: dict[str, Any] = {
            "algorithms": algorithms,
            "options": {
                "verify_signature": True,
                "verify_exp": True,
                "require": ["sub", "exp"],
            },
        }
        if self._settings.auth_jwt_issuer:
            decode_kwargs["issuer"] = self._settings.auth_jwt_issuer

        if self._settings.auth_jwt_audience:
            decode_kwargs["audience"] = self._settings.auth_jwt_audience

        try:
            claims: dict[str, Any] = jwt.decode(
                cleaned_token,
                signing_key,
                **decode_kwargs,
            )
        except ExpiredSignatureError as exc:
            raise AuthenticationError("Authentication token has expired.") from exc
        except InvalidIssuerError as exc:
            raise AuthenticationError("Authentication token issuer is invalid.") from exc
        except InvalidAudienceError as exc:
            raise AuthenticationError("Authentication token audience is invalid.") from exc
        except InvalidTokenError as exc:
            raise AuthenticationError("Authentication token is invalid.") from exc

        return self._claims_to_principal(claims)

    def _resolve_signing_key(self, token: str) -> Any:
        if self._jwks_client is not None:
            try:
                return self._jwks_client.get_signing_key_from_jwt(token).key
            except (PyJWKClientError, InvalidTokenError) as exc:
                raise AuthenticationError("Unable to resolve signing key for token.") from exc

        if self._settings.auth_jwt_public_key:
            return self._settings.auth_jwt_public_key.replace("\\n", "\n")

        if self._settings.auth_jwt_secret_key:
            return self._settings.auth_jwt_secret_key

        raise AuthenticationError(
            "Authentication provider is not configured with a JWKS URL, public key, or secret."
        )

    def _allowed_algorithms(self) -> list[str]:
        algs = [a for a in self._settings.auth_jwt_algorithms if a.lower() != "none"]
        if not algs:
            raise AuthenticationError("No valid JWT verification algorithms configured.")
        return algs

    def _claims_to_principal(self, claims: dict[str, Any]) -> ExecutionPrincipal:
        subject = str(claims.get("sub") or "").strip()
        if not subject:
            raise AuthenticationError("Token is missing a valid subject ('sub') claim.")

        tenant_raw = claims.get("tenant_id") or claims.get("tid") or claims.get("org_id") or ""
        tenant_id = str(tenant_raw).strip()
        if self._settings.auth_require_tenant_claim and not tenant_id:
            raise AuthenticationError("Token is missing a required tenant claim.")

        roles = self._extract_roles(claims)
        permissions = self._extract_permissions(claims)

        return ExecutionPrincipal(
            principal_id=subject,
            tenant_id=tenant_id or self._settings.default_tenant_id,
            roles=frozenset(roles),
            permissions=frozenset(permissions),
            is_authenticated=True,
            auth_method="jwt",
        )

    @staticmethod
    def _extract_roles(claims: dict[str, Any]) -> set[str]:
        roles: set[str] = set()
        raw_roles = claims.get("roles")
        if isinstance(raw_roles, list):
            roles.update(str(r).strip() for r in raw_roles if str(r).strip())
        elif isinstance(raw_roles, str):
            roles.update(
                part.strip() for part in raw_roles.replace(",", " ").split() if part.strip()
            )

        # Standard OIDC realm_access.roles support
        realm_access = claims.get("realm_access")
        if isinstance(realm_access, dict) and isinstance(realm_access.get("roles"), list):
            roles.update(str(r).strip() for r in realm_access["roles"] if str(r).strip())
        return roles

    @staticmethod
    def _extract_permissions(claims: dict[str, Any]) -> set[str]:
        perms: set[str] = set()
        for key in ("permissions", "scp", "scope"):
            val = claims.get(key)
            if isinstance(val, list):
                perms.update(str(p).strip() for p in val if str(p).strip())
            elif isinstance(val, str):
                perms.update(p.strip() for p in val.replace(",", " ").split() if p.strip())
        return perms
