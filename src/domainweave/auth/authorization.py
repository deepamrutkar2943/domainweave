"""Domain-level and object-level authorization checks."""

from __future__ import annotations

from domainweave.core.exceptions import AuthorizationError
from domainweave.domains.schemas import DomainConfig
from domainweave.tools.policy import ExecutionPrincipal

_TENANT_ADMIN_ROLES: frozenset[str] = frozenset({"admin", "tenant_admin"})


def is_tenant_admin(principal: ExecutionPrincipal) -> bool:
    """Return True if the authenticated principal holds a tenant-admin role."""
    return principal.is_authenticated and bool(principal.roles & _TENANT_ADMIN_ROLES)


def authorize_domain_access(principal: ExecutionPrincipal, domain: DomainConfig) -> None:
    """Verify that the principal is authorized to execute within the domain.

    Raises:
        AuthorizationError: If authentication, tenant, role, or permission
            requirements fail.
    """
    if not domain.allow_unauthenticated and not principal.is_authenticated:
        raise AuthorizationError(
            f"Domain '{domain.domain_id}' requires an authenticated principal."
        )

    if (
        domain.allowed_tenants
        and "*" not in domain.allowed_tenants
        and principal.tenant_id not in domain.allowed_tenants
    ):
        raise AuthorizationError(
            f"Tenant '{principal.tenant_id}' is not authorized for domain '{domain.domain_id}'."
        )

    if domain.required_roles and not (set(domain.required_roles) & set(principal.roles)):
        raise AuthorizationError(
            f"Principal '{principal.principal_id}' lacks a required role for domain '{domain.domain_id}'."
        )

    if domain.required_permissions and not set(domain.required_permissions).issubset(
        set(principal.permissions)
    ):
        raise AuthorizationError(
            f"Principal '{principal.principal_id}' lacks required permissions for domain '{domain.domain_id}'."
        )


def authorize_resource_access(
    principal: ExecutionPrincipal,
    *,
    resource_tenant_id: str,
    resource_owner_id: str | None = None,
) -> None:
    """Enforce strict tenant isolation and object-level ownership checks.

    Admin roles never bypass tenant boundaries.
    """
    if principal.tenant_id != resource_tenant_id:
        raise AuthorizationError("Cross-tenant resource access is denied.")

    if resource_owner_id and principal.principal_id != resource_owner_id:
        if is_tenant_admin(principal) or "runs:read_all" in principal.permissions:
            return
        raise AuthorizationError("You do not have permission to access this resource.")
