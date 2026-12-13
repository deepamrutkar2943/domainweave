"""FastAPI dependencies for resolving the trusted ExecutionPrincipal."""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from domainweave.auth.jwt import JWTAuthenticator
from domainweave.core.config import AppSettings, get_settings
from domainweave.core.exceptions import AuthenticationError
from domainweave.tools.policy import ExecutionPrincipal


def get_current_principal(request: Request) -> ExecutionPrincipal:
    """Resolve and validate the caller's ExecutionPrincipal from HTTP headers.

    Never reads identity, roles, tenant ID, or permissions from request bodies
    or untrusted custom headers.
    """
    settings: AppSettings = getattr(request.app.state, "settings", None) or get_settings()
    authenticator: JWTAuthenticator | None = getattr(request.app.state, "authenticator", None)
    if authenticator is None:
        authenticator = JWTAuthenticator(settings)

    auth_required = (
        settings.auth_enabled
        or settings.is_production
        or not settings.auth_allow_unauthenticated_dev
    )

    auth_header = request.headers.get("Authorization")
    if not auth_header:
        if auth_required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication credentials are required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return ExecutionPrincipal.unauthenticated(tenant_id=settings.default_tenant_id)

    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authorization header. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return authenticator.authenticate(token)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=exc.message,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
