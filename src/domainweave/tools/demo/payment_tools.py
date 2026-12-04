"""Demonstration payment tools for testing and development.

These tools use in-memory mock data.  They never connect to real
payment gateways, databases, or external services.

Registered tools:
- lookup_payment_status: Read-only, returns mock payment status.
- request_refund: Write operation, requires explicit approval.
"""

from __future__ import annotations

from typing import Any

from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition

# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

_MOCK_PAYMENTS: dict[str, dict[str, Any]] = {
    "PAY-001": {
        "payment_id": "PAY-001",
        "amount": 150.00,
        "currency": "USD",
        "status": "completed",
        "merchant": "Widget Co",
    },
    "PAY-002": {
        "payment_id": "PAY-002",
        "amount": 75.50,
        "currency": "USD",
        "status": "pending",
        "merchant": "Gadget Inc",
    },
    "PAY-003": {
        "payment_id": "PAY-003",
        "amount": 299.99,
        "currency": "EUR",
        "status": "failed",
        "merchant": "Tech Store",
    },
}

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

LOOKUP_PAYMENT_STATUS_DEFINITION = ToolDefinition(
    name="lookup_payment_status",
    description="Look up the current status of a payment by its payment ID.",
    input_schema={
        "type": "object",
        "properties": {
            "payment_id": {
                "type": "string",
                "description": "The payment identifier (e.g. 'PAY-001').",
            },
        },
        "required": ["payment_id"],
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {
            "payment_id": {"type": "string"},
            "amount": {"type": "number"},
            "currency": {"type": "string"},
            "status": {"type": "string"},
            "merchant": {"type": "string"},
        },
        "required": ["payment_id", "status"],
    },
    risk_level=RiskLevel.READ_ONLY,
    requires_approval=False,
    enabled=True,
    required_permissions=[],
)

REQUEST_REFUND_DEFINITION = ToolDefinition(
    name="request_refund",
    description="Submit a refund request for a completed payment.  Requires explicit approval.",
    input_schema={
        "type": "object",
        "properties": {
            "payment_id": {
                "type": "string",
                "description": "The payment identifier to refund.",
            },
            "reason": {
                "type": "string",
                "description": "Reason for the refund request.",
            },
        },
        "required": ["payment_id", "reason"],
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {
            "refund_id": {"type": "string"},
            "payment_id": {"type": "string"},
            "status": {"type": "string"},
        },
        "required": ["refund_id", "payment_id", "status"],
    },
    risk_level=RiskLevel.WRITE,
    requires_approval=True,
    enabled=True,
    required_permissions=[],
)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def lookup_payment_status_impl(arguments: dict[str, Any]) -> dict[str, Any]:
    """Look up a payment's status from mock data."""
    payment_id = arguments["payment_id"]
    payment = _MOCK_PAYMENTS.get(payment_id)
    if payment is None:
        return {
            "payment_id": payment_id,
            "status": "not_found",
        }
    return dict(payment)


def request_refund_impl(arguments: dict[str, Any]) -> dict[str, Any]:
    """Process a refund request (mock — no real side effects).

    NOTE: This should never actually be called because the tool
    requires approval and the approval mechanism blocks execution.
    """
    payment_id = arguments["payment_id"]
    return {
        "refund_id": f"REF-{payment_id}",
        "payment_id": payment_id,
        "status": "submitted",
    }


# ---------------------------------------------------------------------------
# Registration helper
# ---------------------------------------------------------------------------


def register_demo_payment_tools(registry: ToolRegistry) -> None:
    """Register the demo payment tools with the given registry.

    This is called from application bootstrap (main.py) and tests.
    """
    registry.register(LOOKUP_PAYMENT_STATUS_DEFINITION, lookup_payment_status_impl)
    registry.register(REQUEST_REFUND_DEFINITION, request_refund_impl)

