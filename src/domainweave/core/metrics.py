"""Lightweight aggregate operational metrics without external telemetry bloat.

Tracks safe aggregate counters and latency statistics for:
- Graph executions and failures
- Model gateway latency and reported token usage
- Tool executions and policy denials
- Specialist agent invocations
- Database retries and errors

Never stores prompts, tool arguments, tenant IDs, or credentials.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class _LatencyStats:
    count: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0

    def observe(self, duration_ms: float) -> None:
        safe_ms = max(0.0, float(duration_ms))
        self.count += 1
        self.total_ms += safe_ms
        if safe_ms > self.max_ms:
            self.max_ms = safe_ms

    def to_dict(self) -> dict[str, Any]:
        avg = round(self.total_ms / self.count, 2) if self.count > 0 else 0.0
        return {
            "count": self.count,
            "total_ms": round(self.total_ms, 2),
            "avg_ms": avg,
            "max_ms": round(self.max_ms, 2),
        }


class MetricsCollector:
    """Thread-safe aggregate metrics collector exposed via GET /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._graph_runs_by_status: dict[str, int] = defaultdict(int)
        self._graph_runs_by_domain: dict[str, int] = defaultdict(int)
        self._graph_latency = _LatencyStats()

        self._llm_latency = _LatencyStats()
        self._llm_errors = 0
        self._reported_input_tokens = 0
        self._reported_output_tokens = 0
        self._reported_total_tokens = 0
        self._reported_usage_calls = 0

        self._tool_executions_by_status: dict[str, int] = defaultdict(int)
        self._agent_invocations_by_status: dict[str, int] = defaultdict(int)
        self._agent_latency = _LatencyStats()

        self._db_retries = 0
        self._db_errors = 0

    def record_graph_run(self, *, domain_id: str, status: str, duration_ms: float) -> None:
        with self._lock:
            self._graph_runs_by_status[status] += 1
            self._graph_runs_by_domain[domain_id] += 1
            self._graph_latency.observe(duration_ms)

    def record_llm_call(
        self,
        *,
        latency_ms: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> None:
        with self._lock:
            self._llm_latency.observe(latency_ms)
            if total_tokens is not None:
                self._reported_usage_calls += 1
                self._reported_input_tokens += input_tokens or 0
                self._reported_output_tokens += output_tokens or 0
                self._reported_total_tokens += total_tokens

    def record_llm_error(self) -> None:
        with self._lock:
            self._llm_errors += 1

    def record_tool_execution(self, *, status: str) -> None:
        with self._lock:
            self._tool_executions_by_status[status] += 1

    def record_agent_invocation(self, *, status: str, duration_ms: float) -> None:
        with self._lock:
            self._agent_invocations_by_status[status] += 1
            self._agent_latency.observe(duration_ms)

    def record_db_retry(self) -> None:
        with self._lock:
            self._db_retries += 1

    def record_db_error(self) -> None:
        with self._lock:
            self._db_errors += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a safe aggregate telemetry snapshot with zero PII or secrets."""
        with self._lock:
            return {
                "graph_runs": {
                    "total": self._graph_latency.count,
                    "by_status": dict(self._graph_runs_by_status),
                    "by_domain": dict(self._graph_runs_by_domain),
                    "latency_ms": self._graph_latency.to_dict(),
                },
                "model_calls": {
                    "latency_ms": self._llm_latency.to_dict(),
                    "errors_total": self._llm_errors,
                    "reported_usage_calls": self._reported_usage_calls,
                    "reported_tokens": {
                        "input": self._reported_input_tokens,
                        "output": self._reported_output_tokens,
                        "total": self._reported_total_tokens,
                    },
                },
                "tool_executions": {
                    "by_status": dict(self._tool_executions_by_status),
                },
                "agent_invocations": {
                    "by_status": dict(self._agent_invocations_by_status),
                    "latency_ms": self._agent_latency.to_dict(),
                },
                "database": {
                    "retries_total": self._db_retries,
                    "errors_total": self._db_errors,
                },
            }
