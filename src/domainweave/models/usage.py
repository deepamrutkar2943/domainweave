"""Honest provider token usage and model latency tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from domainweave.core.exceptions import BudgetExceededError
from domainweave.core.metrics import MetricsCollector


@dataclass(frozen=True)
class TokenUsageSummary:
    """Normalized summary of reported LLM token usage and latency for a run."""

    status: str  # "available" | "partial" | "unavailable"
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    llm_calls: int = 0
    total_latency_ms: float = 0.0


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """Aggregates model call latency and reported token usage per run.

    Never fabricates counts when providers or mocks omit usage metadata.
    """

    def __init__(
        self,
        *,
        max_tokens_per_run: int | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        super().__init__()
        self._max_tokens = max_tokens_per_run
        self._metrics = metrics
        self._start_times: dict[UUID, float] = {}
        self._total_calls = 0
        self._reported_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._total_latency_ms = 0.0

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.monotonic()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.monotonic()

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times.pop(run_id, None)
        if self._metrics is not None:
            self._metrics.record_llm_error()

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._total_calls += 1
        started = self._start_times.pop(run_id, None)
        latency_ms = (time.monotonic() - started) * 1000.0 if started is not None else 0.0
        self._total_latency_ms += latency_ms

        extracted = self._extract_usage(response)
        if extracted is None:
            if self._metrics is not None:
                self._metrics.record_llm_call(latency_ms=latency_ms)
            return

        inp, out, tot = extracted
        self._reported_calls += 1
        self._input_tokens += inp
        self._output_tokens += out
        self._total_tokens += tot

        if self._metrics is not None:
            self._metrics.record_llm_call(
                latency_ms=latency_ms,
                input_tokens=inp,
                output_tokens=out,
                total_tokens=tot,
            )

        if self._max_tokens is not None and self._total_tokens > self._max_tokens:
            raise BudgetExceededError(
                f"Token usage ({self._total_tokens}) exceeded configured limit of {self._max_tokens}."
            )

    @staticmethod
    def _extract_usage(response: LLMResult) -> tuple[int, int, int] | None:
        # 1. Check standardized LangChain AIMessage.usage_metadata / response_metadata
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if msg is None:
                    continue
                usage_meta = getattr(msg, "usage_metadata", None)
                if isinstance(usage_meta, dict) and (
                    "total_tokens" in usage_meta or "input_tokens" in usage_meta
                ):
                    inp = int(usage_meta.get("input_tokens") or 0)
                    out = int(usage_meta.get("output_tokens") or 0)
                    tot = int(usage_meta.get("total_tokens") or (inp + out))
                    return inp, out, tot

                resp_meta = getattr(msg, "response_metadata", None)
                if isinstance(resp_meta, dict):
                    token_usage = resp_meta.get("token_usage")
                    if isinstance(token_usage, dict) and token_usage:
                        inp = int(token_usage.get("prompt_tokens") or 0)
                        out = int(token_usage.get("completion_tokens") or 0)
                        tot = int(token_usage.get("total_tokens") or (inp + out))
                        return inp, out, tot

        # 2. Fallback to response.llm_output["token_usage"]
        llm_output = response.llm_output
        if isinstance(llm_output, dict):
            token_usage = llm_output.get("token_usage")
            if isinstance(token_usage, dict) and token_usage:
                inp = int(token_usage.get("prompt_tokens") or 0)
                out = int(token_usage.get("completion_tokens") or 0)
                tot = int(token_usage.get("total_tokens") or (inp + out))
                return inp, out, tot

        return None

    def summary(self) -> TokenUsageSummary:
        """Return honest usage summary without inventing numbers for unreporting providers."""
        if self._total_calls == 0 or self._reported_calls == 0:
            return TokenUsageSummary(
                status="unavailable",
                llm_calls=self._total_calls,
                total_latency_ms=round(self._total_latency_ms, 2),
            )
        status = "available" if self._reported_calls == self._total_calls else "partial"
        return TokenUsageSummary(
            status=status,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._total_tokens,
            llm_calls=self._total_calls,
            total_latency_ms=round(self._total_latency_ms, 2),
        )
