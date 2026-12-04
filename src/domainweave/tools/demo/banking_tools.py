"""Demonstration banking tools for multi-step orchestration testing.

Uses deterministic in-memory mock transactions.  Never connects to
real banking cores or external APIs.
"""

from __future__ import annotations

from typing import Any

from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolDefinition

_MOCK_TRANSACTIONS: list[dict[str, Any]] = [
    {
        "transaction_id": "TXN-1001",
        "date": "2026-12-01T08:42:00Z",
        "merchant": "Corner Coffee Roasters",
        "category": "dining",
        "amount": 6.75,
        "currency": "USD",
        "location": "Seattle, US",
    },
    {
        "transaction_id": "TXN-1002",
        "date": "2026-12-01T18:15:00Z",
        "merchant": "GreenLeaf Market",
        "category": "groceries",
        "amount": 64.20,
        "currency": "USD",
        "location": "Seattle, US",
    },
    {
        "transaction_id": "TXN-1003",
        "date": "2026-12-02T03:14:00Z",
        "merchant": "GlobalLux Electronics Ltd",
        "category": "electronics",
        "amount": 4850.00,
        "currency": "USD",
        "location": "Zurich, CH",
    },
    {
        "transaction_id": "TXN-1004",
        "date": "2026-12-03T12:05:00Z",
        "merchant": "Metro Transit Pass",
        "category": "transport",
        "amount": 35.00,
        "currency": "USD",
        "location": "Seattle, US",
    },
]

LIST_RECENT_TRANSACTIONS_DEFINITION = ToolDefinition(
    name="list_recent_transactions",
    description="Retrieve the user's recent account transactions.",
    input_schema={
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of transactions to return (default 10).",
            },
        },
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "transactions": {"type": "array"},
        },
        "required": ["count", "transactions"],
    },
    risk_level=RiskLevel.READ_ONLY,
    requires_approval=False,
    enabled=True,
    required_permissions=[],
)

FLAG_SUSPICIOUS_TRANSACTION_DEFINITION = ToolDefinition(
    name="flag_suspicious_transaction",
    description="Place a fraud review flag on a transaction. Requires explicit approval.",
    input_schema={
        "type": "object",
        "properties": {
            "transaction_id": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["transaction_id", "reason"],
        "additionalProperties": False,
    },
    output_schema={
        "type": "object",
        "properties": {
            "flag_id": {"type": "string"},
            "transaction_id": {"type": "string"},
            "status": {"type": "string"},
        },
        "required": ["flag_id", "transaction_id", "status"],
    },
    risk_level=RiskLevel.WRITE,
    requires_approval=True,
    enabled=True,
    required_permissions=[],
)


def list_recent_transactions_impl(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return mock recent transactions bounded by limit."""
    limit = int(arguments.get("limit", 10))
    items = _MOCK_TRANSACTIONS[:limit]
    return {
        "count": len(items),
        "transactions": [dict(item) for item in items],
    }


def flag_suspicious_transaction_impl(arguments: dict[str, Any]) -> dict[str, Any]:
    """Mock write operation (blocked at runtime until approved)."""
    txn_id = arguments["transaction_id"]
    return {
        "flag_id": f"FLAG-{txn_id}",
        "transaction_id": txn_id,
        "status": "flagged",
    }


def register_demo_banking_tools(registry: ToolRegistry) -> None:
    """Register demo banking tools with the ToolRegistry."""
    registry.register(LIST_RECENT_TRANSACTIONS_DEFINITION, list_recent_transactions_impl)
    registry.register(FLAG_SUSPICIOUS_TRANSACTION_DEFINITION, flag_suspicious_transaction_impl)
