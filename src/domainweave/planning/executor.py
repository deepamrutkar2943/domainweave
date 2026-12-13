"""Step Executor for multi-step orchestration.

Responsibilities:
- Execute one PlanStep at a time using existing platform services
  (ToolExecutor, KnowledgeRetriever, ModelGateway).
- Enforce idempotency keys so write/side-effecting steps are never
  duplicated across retries or replan loops.
- Re-verify domain scopes at the execution boundary.
- Retry transient execution errors only for read-only tools up to max_retries.
"""

from __future__ import annotations

import hashlib
import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.planning.schemas import PlanStep, StepResult, StepStatus, StepType
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import ExecutionPrincipal
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import RiskLevel, ToolExecutionStatus

logger = logging.getLogger("domainweave.planning.executor")


class StepExecutor:
    """Executes individual PlanSteps safely using DomainWeave services."""

    def __init__(
        self,
        *,
        model_gateway: ModelGateway,
        tool_registry: ToolRegistry,
        tool_executor: ToolExecutor,
        knowledge_store: ChromaKnowledgeStore | None = None,
        retriever: KnowledgeRetriever | None = None,
    ) -> None:
        self._model_gateway = model_gateway
        self._tool_registry = tool_registry
        self._tool_executor = tool_executor
        self._knowledge_store = knowledge_store
        self._retriever = retriever

    def execute_step(
        self,
        step: PlanStep,
        *,
        domain_id: str,
        request_id: str,
        permitted_profiles: list[str],
        enabled_capabilities: list[str],
        knowledge_collections: list[str],
        prior_results: list[StepResult],
        executed_idempotency_keys: set[str],
        principal: ExecutionPrincipal | None = None,
        tenant_id: str | None = None,
    ) -> StepResult:
        """Execute a single validated PlanStep and return a normalized StepResult."""
        if step.step_type == StepType.TOOL_CALL:
            return self._execute_tool_step(
                step=step,
                domain_id=domain_id,
                request_id=request_id,
                enabled_capabilities=enabled_capabilities,
                executed_idempotency_keys=executed_idempotency_keys,
                principal=principal,
            )

        if step.step_type == StepType.KNOWLEDGE_LOOKUP:
            return self._execute_knowledge_step(
                step=step,
                domain_id=domain_id,
                permitted_profiles=permitted_profiles,
                knowledge_collections=knowledge_collections,
                tenant_id=tenant_id,
            )

        return self._execute_reasoning_step(
            step=step,
            permitted_profiles=permitted_profiles,
            prior_results=prior_results,
        )

    def _execute_tool_step(
        self,
        *,
        step: PlanStep,
        domain_id: str,
        request_id: str,
        enabled_capabilities: list[str],
        executed_idempotency_keys: set[str],
        principal: ExecutionPrincipal | None = None,
    ) -> StepResult:
        tool_name = (step.tool_name or "").strip()
        is_side_effecting = self._is_side_effecting_tool(tool_name)
        idem_key = self._resolve_idempotency_key(
            step=step,
            tool_name=tool_name,
            request_id=request_id,
            is_side_effecting=is_side_effecting,
        )

        # Idempotency guard: prevent duplicate execution
        if idem_key and idem_key in executed_idempotency_keys:
            logger.info(
                "Skipping step '%s' (tool='%s'): duplicate idempotency_key '%s'.",
                step.step_id,
                tool_name,
                idem_key,
            )
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.SKIPPED,
                output={"note": "Skipped duplicate invocation via idempotency guard."},
                idempotency_key=idem_key,
                attempts=0,
            )

        active_principal = principal or ExecutionPrincipal.unauthenticated()
        max_attempts = 1 + (0 if is_side_effecting else step.max_retries)
        attempts = 0

        while attempts < max_attempts:
            attempts += 1
            result = self._tool_executor.execute(
                tool_name=tool_name,
                arguments=step.arguments,
                domain_id=domain_id,
                domain_allowed_tools=enabled_capabilities,
                principal=active_principal,
                request_id=request_id,
            )

            if result.status == ToolExecutionStatus.SUCCESS:
                if idem_key:
                    executed_idempotency_keys.add(idem_key)
                return StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.COMPLETED,
                    output=result.result or {},
                    idempotency_key=idem_key,
                    attempts=attempts,
                )

            if result.status == ToolExecutionStatus.PENDING_APPROVAL:
                return StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.PENDING_APPROVAL,
                    requires_approval=True,
                    error_message=result.error_message or "Step requires explicit approval.",
                    idempotency_key=idem_key,
                    attempts=attempts,
                )

            if result.status == ToolExecutionStatus.DENIED:
                return StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.DENIED,
                    error_message=result.error_message or "Step execution was denied by policy.",
                    idempotency_key=idem_key,
                    attempts=attempts,
                )

            if result.status == ToolExecutionStatus.VALIDATION_ERROR:
                return StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.FAILED,
                    error_message=result.error_message or "Tool argument/output validation failed.",
                    idempotency_key=idem_key,
                    attempts=attempts,
                )

            # Transient EXECUTION_ERROR: retry only if attempts remain
            if attempts >= max_attempts:
                return StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.FAILED,
                    error_message=result.error_message or "Tool execution failed.",
                    idempotency_key=idem_key,
                    attempts=attempts,
                )

        return StepResult(
            step_id=step.step_id,
            step_type=step.step_type,
            status=StepStatus.FAILED,
            error_message="Tool execution failed after retries.",
            idempotency_key=idem_key,
            attempts=attempts,
        )

    def _execute_knowledge_step(
        self,
        *,
        step: PlanStep,
        domain_id: str,
        permitted_profiles: list[str],
        knowledge_collections: list[str],
        tenant_id: str | None = None,
    ) -> StepResult:
        if self._retriever is None and self._knowledge_store is None:
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.FAILED,
                error_message="Knowledge store is not configured.",
            )

        requested = step.collections or knowledge_collections
        # Defense-in-depth: strictly intersect with active domain's collections
        scoped_collections = [c for c in requested if c in knowledge_collections]
        if not scoped_collections:
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.DENIED,
                error_message="No authorized knowledge collections available for this step.",
            )

        query = (step.query or step.description).strip()
        try:
            active_retriever = self._retriever
            if active_retriever is None:
                assert self._knowledge_store is not None
                embeddings = self._model_gateway.get_embeddings_model(
                    "embeddings",
                    permitted_profiles=permitted_profiles or None,
                )
                active_retriever = KnowledgeRetriever(
                    store=self._knowledge_store,
                    embeddings=embeddings,
                )

            retrieved = active_retriever.retrieve(
                domain_id=domain_id,
                query=query,
                allowed_collections=scoped_collections,
                tenant_id=tenant_id,
            )
            citations = [
                c.model_dump() for c in KnowledgeRetriever.build_citations(retrieved.results)
            ]
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.COMPLETED,
                output=retrieved.formatted_text or "No matching knowledge documents found.",
                citations=citations,
            )
        except Exception as exc:
            logger.warning("Knowledge lookup step '%s' failed: %s", step.step_id, exc)
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.FAILED,
                error_message=f"Knowledge retrieval failed: {exc}",
            )

    def _execute_reasoning_step(
        self,
        *,
        step: PlanStep,
        permitted_profiles: list[str],
        prior_results: list[StepResult],
    ) -> StepResult:
        prior_summary = self._format_prior_results(prior_results)
        try:
            model = self._model_gateway.get_chat_model(
                "general_response",
                permitted_profiles=permitted_profiles,
            )
            messages = [
                SystemMessage(
                    content=(
                        "You are executing an intermediate reasoning step inside an "
                        "orchestrated workflow. Rely strictly on the provided step outputs "
                        "and evidence. Be concise and factual."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Task Step: {step.description}\n"
                        f"Expected Outcome: {step.expected_outcome}\n\n"
                        f"Prior Step Outputs:\n{prior_summary}"
                    )
                ),
            ]
            response = model.invoke(messages)
            text = response.content if hasattr(response, "content") else str(response)
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.COMPLETED,
                output=str(text).strip(),
            )
        except Exception as exc:
            logger.error("Reasoning step '%s' failed: %s", step.step_id, exc)
            return StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=StepStatus.FAILED,
                error_message=f"Reasoning step failed: {exc}",
            )

    def _is_side_effecting_tool(self, tool_name: str) -> bool:
        if not self._tool_registry.has_tool(tool_name):
            return False
        defn = self._tool_registry.get_definition(tool_name)
        return defn.risk_level in {RiskLevel.WRITE, RiskLevel.DESTRUCTIVE}

    @staticmethod
    def _resolve_idempotency_key(
        *,
        step: PlanStep,
        tool_name: str,
        request_id: str,
        is_side_effecting: bool,
    ) -> str | None:
        if step.idempotency_key and step.idempotency_key.strip():
            return step.idempotency_key.strip()
        if not is_side_effecting:
            return None
        payload = json.dumps(step.arguments, sort_keys=True, default=str)
        digest = hashlib.sha256(f"{request_id}:{tool_name}:{payload}".encode()).hexdigest()[:16]
        return f"auto_{tool_name}_{digest}"

    @staticmethod
    def _format_prior_results(prior_results: list[StepResult]) -> str:
        if not prior_results:
            return "None"
        lines: list[str] = []
        for res in prior_results:
            lines.append(
                f"- [{res.step_id}] ({res.step_type.value}, status={res.status.value}): "
                f"{res.output if res.output is not None else res.error_message}"
            )
        return "\n".join(lines)
