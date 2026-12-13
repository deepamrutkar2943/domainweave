"""Nodes for the LangGraph Cognitive Core workflow.

Each node represents an isolated cognitive responsibility:
- analyze_intent: Uses Model Gateway to classify user intent & complexity.
- route_request: Deterministic routing based on analysis & domain permissions.
- retrieve_context: Queries domain knowledge collections (Milestone 5B).
- generate_response: Produces grounded response for informational tasks.
- handle_unsupported: Controlled response for unsupported action requests.
- propose_tool / execute_tool / generate_tool_response: Single-tool path (Milestone 4).
- plan_tasks / validate_plan / execute_next_step / evaluate_step_outcome /
  replan_tasks / synthesize_final_response: Multi-step orchestration (Milestone 6).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from domainweave.agent.schemas import (
    CognitiveGraphState,
    IntentAnalysisResult,
    IntentCategory,
    RouteChoice,
    RunStatus,
    TaskType,
)
from domainweave.agents.dispatcher import AgentDispatcher
from domainweave.agents.schemas import AgentExecutionStatus
from domainweave.agents.supervisor import AgentSupervisor
from domainweave.core.exceptions import (
    AgentDelegationError,
    PlanExecutionError,
    PlanValidationError,
)
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.planning.evaluator import OutcomeEvaluator
from domainweave.planning.executor import StepExecutor
from domainweave.planning.planner import TaskPlanner
from domainweave.planning.schemas import (
    ExecutionPlan,
    PlanBudget,
    PlanStatus,
    PlanStep,
    StepResult,
    StepStatus,
    StepType,
)
from domainweave.planning.validator import PlanValidator
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import ExecutionPrincipal
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import ToolExecutionStatus, ToolInvocationRequest

logger = logging.getLogger("domainweave.agent.nodes")

ANALYSIS_SYSTEM_PROMPT = """You are a precise Intent Analyzer for an Agentic AI Platform.
Analyze the user message and output structured JSON matching the schema:
- category: "informational", "explanation", "summarization", or "action"
- task_type: "direct_answer", "analysis", "action_request", "multi_step", or "unsupported"
- rationale: A concise sentence explaining why
- required_capabilities: A list of specific capability/tool names if actions are requested
- is_complex: true ONLY if the request requires multiple coordinated operations (e.g. fetching data, checking policies, and analyzing/summarizing across steps); otherwise false.

Do NOT attempt to execute the request. Only analyze and classify it.
"""

TOOL_PROPOSAL_SYSTEM_PROMPT = """You are a precise Tool Selector for an Agentic AI Platform.
Given the user message and the list of available tools, propose a single tool invocation.

Output structured JSON matching the schema:
- tool_name: The exact name of the tool to invoke
- arguments: A dict of arguments to pass to the tool

Available tools:
{tools_description}

If no tool matches the user's request, use tool_name "none".
Only propose ONE tool per invocation. Do NOT execute the tool.
"""

RAG_GROUNDED_SYSTEM_PROMPT = """You are a precise assistant answering questions for the active domain.
Use the following verified reference context to answer the user's question accurately.
Do not invent policies, numbers, or rules not supported by the context.
{citation_instruction}

Reference Context:
{context}
"""

FINAL_SYNTHESIS_SYSTEM_PROMPT = """You are the Final Synthesizer for an orchestrated AI workflow.
Synthesize a clear, accurate final answer using ONLY the verified step outputs and retrieved knowledge below.
Do not fabricate tool outputs, transaction details, or policy rules.
{citation_instruction}
"""


def create_intent_analyzer_node(model_gateway: ModelGateway):
    """Node factory for Intent and Task Analyzer."""

    def analyze_intent(state: CognitiveGraphState) -> dict[str, Any]:
        message = state.get("message", "")
        permitted = state.get("permitted_profiles", [])

        fallback_analysis = IntentAnalysisResult(
            category=IntentCategory.UNKNOWN,
            task_type=TaskType.UNSUPPORTED,
            rationale="Failed to analyze intent safely.",
        ).model_dump()

        try:
            model = model_gateway.get_chat_model(
                "classification",
                permitted_profiles=permitted,
            )
            structured_model = model.with_structured_output(IntentAnalysisResult)
            messages = [
                SystemMessage(content=ANALYSIS_SYSTEM_PROMPT),
                HumanMessage(content=message),
            ]
            result = structured_model.invoke(messages)

            if isinstance(result, IntentAnalysisResult):
                analysis_data = result.model_dump()
            elif isinstance(result, dict):
                analysis_data = IntentAnalysisResult(**result).model_dump()
            else:
                analysis_data = fallback_analysis

            return {"analysis": analysis_data}

        except Exception as exc:
            logger.warning("Intent analysis failed or fallback triggered: %s", exc)
            return {"analysis": fallback_analysis}

    return analyze_intent


def route_request(state: CognitiveGraphState) -> dict[str, Any]:
    """Deterministic routing node.

    Evaluates intent analysis, domain policies, capabilities, and knowledge
    collections to choose simple or multi-step orchestration paths.
    """
    analysis_dict = state.get("analysis", {})
    category = analysis_dict.get("category", IntentCategory.UNKNOWN.value)
    task_type = analysis_dict.get("task_type", TaskType.UNSUPPORTED.value)
    is_complex = bool(analysis_dict.get("is_complex", False)) or (
        task_type == TaskType.MULTI_STEP.value
    )
    required_caps = analysis_dict.get("required_capabilities", [])
    enabled_caps = state.get("enabled_capabilities", [])
    knowledge_collections = state.get("knowledge_collections", [])
    allow_multi_step = bool(state.get("allow_multi_step", False))

    # Multi-step path is enabled only when domain policy permits it and task is complex
    if allow_multi_step and is_complex and category != IntentCategory.UNKNOWN.value:
        return {
            "route": RouteChoice.MULTI_STEP_PLAN.value,
            "run_started_at": state.get("run_started_at") or time.monotonic(),
            "step_results": [],
            "agent_results": [],
            "executed_idempotency_keys": [],
            "replan_count": 0,
            "tool_calls_used": 0,
            "agent_invocations_used": 0,
        }

    if category == IntentCategory.ACTION.value:
        if required_caps and any(cap in enabled_caps for cap in required_caps):
            return {
                "route": RouteChoice.EXECUTE_TOOL.value,
            }
        return {
            "route": RouteChoice.UNSUPPORTED_ACTION.value,
            "status": RunStatus.UNSUPPORTED.value,
        }

    if category in {
        IntentCategory.INFORMATIONAL.value,
        IntentCategory.EXPLANATION.value,
        IntentCategory.SUMMARIZATION.value,
    }:
        if knowledge_collections:
            return {
                "route": RouteChoice.RETRIEVE_AND_GENERATE.value,
            }
        return {
            "route": RouteChoice.GENERATE_RESPONSE.value,
        }

    return {
        "route": RouteChoice.UNSUPPORTED_ACTION.value,
        "status": RunStatus.UNSUPPORTED.value,
    }


def create_context_retriever_node(
    model_gateway: ModelGateway,
    knowledge_store: ChromaKnowledgeStore | None = None,
    retriever: KnowledgeRetriever | None = None,
):
    """Node factory for domain-scoped RAG context retrieval."""

    def retrieve_context(state: CognitiveGraphState) -> dict[str, Any]:
        collections = state.get("knowledge_collections", [])
        if not collections or (knowledge_store is None and retriever is None):
            return {"retrieved_context": "", "citations": []}

        domain_id = state.get("domain_id", "")
        message = state.get("message", "")
        permitted = state.get("permitted_profiles", [])
        raw_principal = state.get("principal")
        tenant_id = (
            ExecutionPrincipal.from_dict(raw_principal).tenant_id
            if isinstance(raw_principal, dict) and raw_principal
            else None
        )

        try:
            active_retriever = retriever
            if active_retriever is None:
                assert knowledge_store is not None
                embeddings = model_gateway.get_embeddings_model(
                    "embeddings",
                    permitted_profiles=permitted or None,
                )
                active_retriever = KnowledgeRetriever(
                    store=knowledge_store,
                    embeddings=embeddings,
                )

            retrieved = active_retriever.retrieve(
                domain_id=domain_id,
                query=message,
                allowed_collections=collections,
                tenant_id=tenant_id,
            )
            citations = [
                c.model_dump() for c in KnowledgeRetriever.build_citations(retrieved.results)
            ]
            return {
                "retrieved_context": retrieved.formatted_text,
                "citations": citations,
            }
        except Exception as exc:
            logger.warning("Context retrieval failed; continuing without RAG context: %s", exc)
            return {"retrieved_context": "", "citations": []}

    return retrieve_context


def create_response_generator_node(model_gateway: ModelGateway):
    """Node factory for general and RAG-grounded response generation."""

    def generate_response(state: CognitiveGraphState) -> dict[str, Any]:
        message = state.get("message", "")
        permitted = state.get("permitted_profiles", [])
        retrieved_context = state.get("retrieved_context", "")
        require_citations = bool(state.get("require_citations", False))

        try:
            model = model_gateway.get_chat_model(
                "general_response",
                permitted_profiles=permitted,
            )

            if retrieved_context:
                citation_instruction = (
                    "Include inline citations using the exact source tags (e.g. [Doc-1], [Doc-2])."
                    if require_citations
                    else "Cite sources with [Doc-X] tags when referencing specific policy rules."
                )
                sys_prompt = RAG_GROUNDED_SYSTEM_PROMPT.format(
                    citation_instruction=citation_instruction,
                    context=retrieved_context,
                )
                messages = [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=message),
                ]
            else:
                messages = [HumanMessage(content=message)]

            response = model.invoke(messages)
            text = response.content if hasattr(response, "content") else str(response)

            return {
                "response": str(text).strip(),
                "status": RunStatus.COMPLETED.value,
                "model_profile_used": "general_response",
            }
        except Exception as exc:
            logger.error("Response generation failed: %s", exc)
            return {
                "response": "An error occurred while generating a response.",
                "status": RunStatus.FAILED.value,
                "error_message": str(exc),
            }

    return generate_response


def handle_unsupported_action(state: CognitiveGraphState) -> dict[str, Any]:
    """Controlled response for unsupported actions."""
    analysis = state.get("analysis", {})
    required_caps = analysis.get("required_capabilities", [])

    if required_caps:
        msg = (
            f"The requested action requires capability {required_caps}, "
            f"which is not supported or permitted in the current domain."
        )
    else:
        msg = "This type of action or request is not currently supported by the active domain."

    return {
        "response": msg,
        "status": RunStatus.UNSUPPORTED.value,
    }


# ---------------------------------------------------------------------------
# Milestone 4: Tool Execution Nodes
# ---------------------------------------------------------------------------


def create_tool_proposal_node(
    model_gateway: ModelGateway,
    tool_registry: ToolRegistry,
):
    """Node factory for LLM-based single tool proposal."""

    def propose_tool(state: CognitiveGraphState) -> dict[str, Any]:
        message = state.get("message", "")
        permitted = state.get("permitted_profiles", [])
        enabled_caps = state.get("enabled_capabilities", [])

        tools_desc_parts = []
        for tool_name in enabled_caps:
            if tool_registry.has_tool(tool_name):
                defn = tool_registry.get_definition(tool_name)
                tools_desc_parts.append(
                    f"- {defn.name}: {defn.description}\n  Input: {defn.input_schema}"
                )

        if not tools_desc_parts:
            return {
                "route": RouteChoice.UNSUPPORTED_ACTION.value,
                "status": RunStatus.UNSUPPORTED.value,
                "response": "No tools are available in the current domain.",
            }

        tools_description = "\n".join(tools_desc_parts)

        try:
            model = model_gateway.get_chat_model(
                "classification",
                permitted_profiles=permitted,
            )
            structured_model = model.with_structured_output(ToolInvocationRequest)
            messages = [
                SystemMessage(
                    content=TOOL_PROPOSAL_SYSTEM_PROMPT.format(
                        tools_description=tools_description,
                    ),
                ),
                HumanMessage(content=message),
            ]
            result = structured_model.invoke(messages)

            if isinstance(result, ToolInvocationRequest):
                proposal = result
            elif isinstance(result, dict):
                proposal = ToolInvocationRequest(**result)
            else:
                return {
                    "route": RouteChoice.UNSUPPORTED_ACTION.value,
                    "status": RunStatus.FAILED.value,
                    "response": "Failed to generate a valid tool proposal.",
                }

            if proposal.tool_name == "none":
                return {
                    "route": RouteChoice.UNSUPPORTED_ACTION.value,
                    "status": RunStatus.UNSUPPORTED.value,
                    "response": "No suitable tool found for this request.",
                }

            return {
                "tool_name": proposal.tool_name,
                "tool_arguments": proposal.arguments,
            }

        except Exception as exc:
            logger.error("Tool proposal failed: %s", exc)
            return {
                "route": RouteChoice.UNSUPPORTED_ACTION.value,
                "status": RunStatus.FAILED.value,
                "response": "Failed to propose a tool invocation.",
            }

    return propose_tool


def create_tool_execution_node(tool_executor: ToolExecutor):
    """Node factory for authorized single tool execution."""

    def execute_tool(state: CognitiveGraphState) -> dict[str, Any]:
        tool_name = state.get("tool_name", "")
        tool_arguments = state.get("tool_arguments", {})
        domain_id = state.get("domain_id", "")
        enabled_caps = state.get("enabled_capabilities", [])
        request_id = state.get("request_id", "")

        principal = ExecutionPrincipal.from_dict(state.get("principal"))

        result = tool_executor.execute(
            tool_name=tool_name,
            arguments=tool_arguments,
            domain_id=domain_id,
            domain_allowed_tools=enabled_caps,
            principal=principal,
            request_id=request_id,
        )

        if result.status == ToolExecutionStatus.SUCCESS:
            return {
                "tool_result": result.result or {},
                "tool_execution_status": result.status.value,
                "status": RunStatus.COMPLETED.value,
            }
        if result.status == ToolExecutionStatus.PENDING_APPROVAL:
            return {
                "tool_execution_status": result.status.value,
                "status": RunStatus.PENDING_APPROVAL.value,
                "response": result.error_message or "Tool execution requires approval.",
            }
        if result.status == ToolExecutionStatus.DENIED:
            return {
                "tool_execution_status": result.status.value,
                "status": RunStatus.DENIED.value,
                "response": result.error_message or "Tool execution was denied.",
            }
        return {
            "tool_execution_status": result.status.value,
            "status": RunStatus.FAILED.value,
            "response": result.error_message or "Tool execution failed.",
        }

    return execute_tool


def create_tool_response_generator_node(model_gateway: ModelGateway):
    """Node factory for generating a response that incorporates tool results."""

    def generate_tool_response(state: CognitiveGraphState) -> dict[str, Any]:
        message = state.get("message", "")
        tool_name = state.get("tool_name", "")
        tool_result = state.get("tool_result", {})
        permitted = state.get("permitted_profiles", [])

        try:
            model = model_gateway.get_chat_model(
                "general_response",
                permitted_profiles=permitted,
            )
            prompt = (
                f"The user asked: {message}\n\n"
                f"The tool '{tool_name}' returned the following result:\n"
                f"{tool_result}\n\n"
                f"Provide a clear, helpful response based on this information."
            )
            response = model.invoke([HumanMessage(content=prompt)])
            text = response.content if hasattr(response, "content") else str(response)

            return {
                "response": str(text).strip(),
                "status": RunStatus.COMPLETED.value,
                "model_profile_used": "general_response",
            }
        except Exception as exc:
            logger.error("Tool response generation failed: %s", exc)
            return {
                "response": f"Tool '{tool_name}' result: {tool_result}",
                "status": RunStatus.COMPLETED.value,
            }

    return generate_tool_response


# ---------------------------------------------------------------------------
# Milestone 6: Multi-Step Planning & Orchestration Nodes
# ---------------------------------------------------------------------------


def _budget_from_state(state: CognitiveGraphState) -> PlanBudget:
    return PlanBudget(
        max_steps=int(state.get("max_plan_steps", 6)),
        max_tool_calls=int(state.get("max_tool_calls_per_run", 5)),
        max_replan_iterations=int(state.get("max_replan_iterations", 2)),
        execution_timeout_seconds=float(state.get("execution_timeout_seconds", 120.0)),
    )


def create_task_planner_node(task_planner: TaskPlanner):
    """Node factory for initial ExecutionPlan generation."""

    def plan_tasks(state: CognitiveGraphState) -> dict[str, Any]:
        budget = _budget_from_state(state)
        try:
            plan = task_planner.create_plan(
                message=state.get("message", ""),
                permitted_profiles=state.get("permitted_profiles", []),
                enabled_capabilities=state.get("enabled_capabilities", []),
                knowledge_collections=state.get("knowledge_collections", []),
                budget=budget,
            )
            return {
                "plan": plan.model_dump(),
                "plan_status": PlanStatus.PENDING.value,
                "plan_validation_error": None,
            }
        except PlanExecutionError as exc:
            logger.warning("Task planner error: %s", exc)
            return {
                "plan_status": PlanStatus.FAILED.value,
                "plan_validation_error": str(exc),
            }

    return plan_tasks


def create_plan_validator_node(plan_validator: PlanValidator):
    """Node factory for deterministic plan validation."""

    def validate_plan(state: CognitiveGraphState) -> dict[str, Any]:
        if state.get("plan_status") == PlanStatus.FAILED.value or not state.get("plan"):
            return {
                "plan_status": PlanStatus.FAILED.value,
                "plan_validation_error": state.get("plan_validation_error")
                or "No execution plan available to validate.",
            }

        budget = _budget_from_state(state)
        try:
            plan = ExecutionPlan(**state["plan"])
            plan_validator.validate_plan(
                plan,
                domain_allowed_tools=state.get("enabled_capabilities", []),
                domain_allowed_collections=state.get("knowledge_collections", []),
                budget=budget,
            )
            return {
                "plan_status": PlanStatus.VALIDATED.value,
                "plan_validation_error": None,
            }
        except PlanValidationError as exc:
            logger.warning("Plan validation rejected plan: %s", exc)
            return {
                "plan_status": PlanStatus.FAILED.value,
                "plan_validation_error": str(exc),
            }

    return validate_plan


def _select_next_ready_step(
    plan: ExecutionPlan,
    existing_results: list[StepResult],
) -> PlanStep | None:
    """Pick the first step whose dependencies completed and that has not run yet."""
    attempted_ids = {r.step_id for r in existing_results}
    succeeded_ids = {
        r.step_id
        for r in existing_results
        if r.status in {StepStatus.COMPLETED, StepStatus.SKIPPED}
    }
    for step in plan.steps:
        if step.step_id in attempted_ids:
            continue
        if all(dep in succeeded_ids for dep in step.depends_on):
            return step
    return None


def create_step_executor_node(step_executor: StepExecutor):
    """Node factory that executes the next ready step inside budget limits."""

    def execute_next_step(state: CognitiveGraphState) -> dict[str, Any]:
        budget = _budget_from_state(state)
        started_at = float(state.get("run_started_at") or time.monotonic())
        if (time.monotonic() - started_at) > budget.execution_timeout_seconds:
            return {
                "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                "plan_validation_error": "Execution time budget exceeded.",
                "current_step_id": None,
            }

        plan = ExecutionPlan(**state["plan"])
        prior_results = [StepResult(**r) for r in state.get("step_results", [])]
        step = _select_next_ready_step(plan, prior_results)

        if step is None:
            return {
                "plan_status": PlanStatus.COMPLETED.value,
                "current_step_id": None,
            }

        tool_calls_used = int(state.get("tool_calls_used", 0))
        if step.step_type == StepType.TOOL_CALL and tool_calls_used >= budget.max_tool_calls:
            return {
                "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                "plan_validation_error": (
                    f"Tool call budget of {budget.max_tool_calls} exhausted."
                ),
                "current_step_id": step.step_id,
            }

        raw_principal = state.get("principal")
        principal = ExecutionPrincipal.from_dict(raw_principal)
        tenant_id = (
            principal.tenant_id if isinstance(raw_principal, dict) and raw_principal else None
        )
        idem_keys = set(state.get("executed_idempotency_keys", []))
        result = step_executor.execute_step(
            step,
            domain_id=state.get("domain_id", ""),
            request_id=state.get("request_id", ""),
            permitted_profiles=state.get("permitted_profiles", []),
            enabled_capabilities=state.get("enabled_capabilities", []),
            knowledge_collections=state.get("knowledge_collections", []),
            prior_results=prior_results,
            executed_idempotency_keys=idem_keys,
            principal=principal,
            tenant_id=tenant_id,
        )

        updated_results = [*state.get("step_results", []), result.model_dump()]
        if step.step_type == StepType.TOOL_CALL and result.attempts > 0:
            tool_calls_used += 1

        # Merge unique citations collected during knowledge steps
        existing_citations = list(state.get("citations", []))
        seen_tags = {
            (c.get("source"), c.get("section"), c.get("excerpt")) for c in existing_citations
        }
        for cit in result.citations:
            key = (cit.get("source"), cit.get("section"), cit.get("excerpt"))
            if key not in seen_tags:
                seen_tags.add(key)
                existing_citations.append(cit)

        next_plan_status = PlanStatus.IN_PROGRESS.value
        if result.status == StepStatus.PENDING_APPROVAL:
            next_plan_status = PlanStatus.PENDING_APPROVAL.value
        elif result.status == StepStatus.DENIED:
            next_plan_status = PlanStatus.DENIED.value

        return {
            "current_step_id": step.step_id,
            "step_results": updated_results,
            "executed_idempotency_keys": sorted(idem_keys),
            "tool_calls_used": tool_calls_used,
            "citations": existing_citations,
            "plan_status": next_plan_status,
        }

    return execute_next_step


def create_supervisor_dispatch_node(
    *,
    supervisor: AgentSupervisor,
    dispatcher: AgentDispatcher,
    step_executor: StepExecutor,
):
    """Async node factory coordinating specialist subgraph fan-out and local reasoning."""

    async def supervisor_dispatch(state: CognitiveGraphState) -> dict[str, Any]:
        budget = _budget_from_state(state)
        started_at = float(state.get("run_started_at") or time.monotonic())
        if (time.monotonic() - started_at) > budget.execution_timeout_seconds:
            return {
                "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                "plan_validation_error": "Execution time budget exceeded.",
                "current_step_id": None,
            }

        plan = ExecutionPlan(**state["plan"])
        prior_results = [StepResult(**r) for r in state.get("step_results", [])]
        ready_steps = supervisor.select_ready_steps(plan, prior_results)

        if not ready_steps:
            return {
                "plan_status": PlanStatus.COMPLETED.value,
                "current_step_id": None,
            }

        # Reasoning steps run locally in the orchestrator without external specialist dispatch
        if ready_steps[0].step_type == StepType.REASONING:
            step = ready_steps[0]
            raw_principal = state.get("principal")
            principal = ExecutionPrincipal.from_dict(raw_principal)
            tenant_id = (
                principal.tenant_id if isinstance(raw_principal, dict) and raw_principal else None
            )
            idem_keys = set(state.get("executed_idempotency_keys", []))
            res = step_executor.execute_step(
                step,
                domain_id=state.get("domain_id", ""),
                request_id=state.get("request_id", ""),
                permitted_profiles=state.get("permitted_profiles", []),
                enabled_capabilities=state.get("enabled_capabilities", []),
                knowledge_collections=state.get("knowledge_collections", []),
                prior_results=prior_results,
                executed_idempotency_keys=idem_keys,
                principal=principal,
                tenant_id=tenant_id,
            )
            return {
                "current_step_id": step.step_id,
                "step_results": [*state.get("step_results", []), res.model_dump()],
                "plan_status": PlanStatus.IN_PROGRESS.value,
            }

        # Check specialist invocation budget
        max_invocations = int(state.get("max_agent_invocations", 6))
        invocations_used = int(state.get("agent_invocations_used", 0))
        remaining_budget = max_invocations - invocations_used
        if remaining_budget <= 0:
            return {
                "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                "plan_validation_error": (
                    f"Specialist invocation budget of {max_invocations} exhausted."
                ),
            }

        # Check tool call budget for ready tool steps
        tool_calls_used = int(state.get("tool_calls_used", 0))
        specialist_candidates = [s for s in ready_steps if s.step_type != StepType.REASONING]
        batch_steps, run_parallel = supervisor.prepare_batch(
            ready_steps=specialist_candidates,
            allow_parallel_agents=bool(state.get("allow_parallel_agents", True)),
            remaining_invocation_budget=remaining_budget,
        )

        # Enforce max_tool_calls_per_run before dispatching
        planned_tool_calls = sum(1 for s in batch_steps if s.step_type == StepType.TOOL_CALL)
        if tool_calls_used + planned_tool_calls > budget.max_tool_calls:
            allowed_slots = max(0, budget.max_tool_calls - tool_calls_used)
            if allowed_slots == 0 and any(s.step_type == StepType.TOOL_CALL for s in batch_steps):
                return {
                    "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                    "plan_validation_error": f"Tool call budget of {budget.max_tool_calls} exhausted.",
                }
            batch_steps = [batch_steps[0]]
            run_parallel = False

        domain_id = state.get("domain_id", "")
        request_id = state.get("request_id", "")
        allowed_agents = state.get("allowed_agents", [])
        allowed_tools = state.get("enabled_capabilities", [])
        allowed_collections = state.get("knowledge_collections", [])
        permitted_profiles = state.get("permitted_profiles", [])
        idem_keys_list = list(state.get("executed_idempotency_keys", []))
        raw_principal = state.get("principal")
        principal = (
            ExecutionPrincipal.from_dict(raw_principal)
            if isinstance(raw_principal, dict) and raw_principal
            else None
        )

        tasks = []
        for step in batch_steps:
            try:
                specialist = supervisor.select_specialist(
                    step,
                    domain_id=domain_id,
                    domain_allowed_agents=allowed_agents,
                )
            except AgentDelegationError as exc:
                failed_step = StepResult(
                    step_id=step.step_id,
                    step_type=step.step_type,
                    status=StepStatus.DENIED,
                    error_message=str(exc),
                )
                return {
                    "current_step_id": step.step_id,
                    "step_results": [*state.get("step_results", []), failed_step.model_dump()],
                    "plan_status": PlanStatus.DENIED.value,
                }

            tasks.append(
                supervisor.build_task(
                    step=step,
                    specialist=specialist,
                    parent_execution_id=request_id,
                    domain_id=domain_id,
                    permitted_profiles=permitted_profiles,
                    domain_allowed_tools=allowed_tools,
                    domain_allowed_collections=allowed_collections,
                    executed_idempotency_keys=idem_keys_list,
                    principal=principal,
                )
            )

        agent_results = await dispatcher.dispatch_batch(
            tasks,
            domain_allowed_agents=allowed_agents,
            domain_allowed_tools=allowed_tools,
            domain_allowed_collections=allowed_collections,
            max_delegation_depth=int(state.get("max_delegation_depth", 1)),
            run_in_parallel=run_parallel,
        )

        # Aggregate specialist outputs & citations into parent graph state
        updated_step_results = list(state.get("step_results", []))
        updated_agent_results = list(state.get("agent_results", []))
        updated_citations = list(state.get("citations", []))
        seen_cits = {
            (c.get("source"), c.get("section"), c.get("excerpt")) for c in updated_citations
        }
        idem_keys_set = set(idem_keys_list)

        next_plan_status = PlanStatus.IN_PROGRESS.value
        for step, a_res in zip(batch_steps, agent_results, strict=False):
            updated_agent_results.append(a_res.model_dump())
            invocations_used += 1

            if (
                step.step_type == StepType.TOOL_CALL
                and a_res.status != AgentExecutionStatus.SKIPPED
            ):
                tool_calls_used += 1

            if a_res.status == AgentExecutionStatus.COMPLETED:
                s_status = StepStatus.COMPLETED
                idem_val = a_res.metadata.get("idempotency_key")
                if idem_val:
                    idem_keys_set.add(str(idem_val))
            elif a_res.status == AgentExecutionStatus.SKIPPED:
                s_status = StepStatus.SKIPPED
            elif a_res.status == AgentExecutionStatus.PENDING_APPROVAL:
                s_status = StepStatus.PENDING_APPROVAL
                next_plan_status = PlanStatus.PENDING_APPROVAL.value
            elif a_res.status == AgentExecutionStatus.DENIED:
                s_status = StepStatus.DENIED
                next_plan_status = PlanStatus.DENIED.value
            else:
                s_status = StepStatus.FAILED

            output_payload: dict[str, Any] | str | None = a_res.structured_result
            if step.step_type == StepType.KNOWLEDGE_LOOKUP and isinstance(
                a_res.structured_result, dict
            ):
                output_payload = a_res.structured_result.get("summary") or a_res.structured_result

            for cit in a_res.evidence_references:
                key = (cit.get("source"), cit.get("section"), cit.get("excerpt"))
                if key not in seen_cits:
                    seen_cits.add(key)
                    updated_citations.append(cit)

            step_res = StepResult(
                step_id=step.step_id,
                step_type=step.step_type,
                status=s_status,
                output=output_payload,
                citations=a_res.evidence_references,
                error_message=a_res.error_message,
                requires_approval=a_res.requires_approval,
                idempotency_key=a_res.metadata.get("idempotency_key"),
            )
            updated_step_results.append(step_res.model_dump())

        return {
            "current_step_id": batch_steps[-1].step_id,
            "step_results": updated_step_results,
            "agent_results": updated_agent_results,
            "citations": updated_citations,
            "executed_idempotency_keys": sorted(idem_keys_set),
            "tool_calls_used": tool_calls_used,
            "agent_invocations_used": invocations_used,
            "plan_status": next_plan_status,
        }

    return supervisor_dispatch


def create_outcome_evaluator_node(outcome_evaluator: OutcomeEvaluator):
    """Node factory that checks step outcome and decides completion vs replanning."""

    def evaluate_step_outcome(state: CognitiveGraphState) -> dict[str, Any]:
        plan_status = state.get("plan_status", "")
        if plan_status in {
            PlanStatus.PENDING_APPROVAL.value,
            PlanStatus.DENIED.value,
            PlanStatus.BUDGET_EXHAUSTED.value,
            PlanStatus.COMPLETED.value,
        }:
            return {}

        plan = ExecutionPlan(**state["plan"])
        results = [StepResult(**r) for r in state.get("step_results", [])]
        if not results:
            return {"plan_status": PlanStatus.FAILED.value}

        latest_result = results[-1]
        step = next((s for s in plan.steps if s.step_id == latest_result.step_id), None)
        if step is None:
            return {"plan_status": PlanStatus.FAILED.value}

        remaining_step = _select_next_ready_step(plan, results)
        has_remaining = remaining_step is not None

        evaluation = outcome_evaluator.evaluate(
            goal=plan.goal,
            step=step,
            step_result=latest_result,
            has_remaining_steps=has_remaining,
            permitted_profiles=state.get("permitted_profiles", []),
        )

        budget = _budget_from_state(state)
        replan_count = int(state.get("replan_count", 0))

        if evaluation.should_replan:
            if replan_count < budget.max_replan_iterations:
                next_status = "needs_replan"
            else:
                next_status = PlanStatus.BUDGET_EXHAUSTED.value
        elif evaluation.goal_satisfied or not has_remaining:
            next_status = PlanStatus.COMPLETED.value
        else:
            next_status = PlanStatus.IN_PROGRESS.value

        return {
            "last_evaluation": evaluation.model_dump(),
            "plan_status": next_status,
        }

    return evaluate_step_outcome


def create_replan_node(
    task_planner: TaskPlanner,
    plan_validator: PlanValidator,
):
    """Node factory for bounded replanning on recoverable step failures."""

    def replan_tasks(state: CognitiveGraphState) -> dict[str, Any]:
        budget = _budget_from_state(state)
        replan_count = int(state.get("replan_count", 0)) + 1

        if replan_count > budget.max_replan_iterations:
            return {
                "replan_count": replan_count,
                "plan_status": PlanStatus.BUDGET_EXHAUSTED.value,
                "plan_validation_error": "Maximum replan iterations exceeded.",
            }

        plan = ExecutionPlan(**state["plan"])
        all_results = [StepResult(**r) for r in state.get("step_results", [])]
        failed_result = all_results[-1]
        failed_step = next(s for s in plan.steps if s.step_id == failed_result.step_id)
        completed_results = [
            r for r in all_results if r.status in {StepStatus.COMPLETED, StepStatus.SKIPPED}
        ]
        completed_ids = {r.step_id for r in completed_results}

        try:
            decision = task_planner.replan(
                goal=plan.goal,
                completed_results=completed_results,
                failed_step=failed_step,
                failure_reason=failed_result.error_message or "Step failed.",
                permitted_profiles=state.get("permitted_profiles", []),
                enabled_capabilities=state.get("enabled_capabilities", []),
                knowledge_collections=state.get("knowledge_collections", []),
                budget=budget,
            )

            if not decision.should_continue:
                return {
                    "replan_count": replan_count,
                    "plan_status": PlanStatus.FAILED.value,
                    "plan_validation_error": decision.rationale
                    or "Execution stopped safely after replan check.",
                }

            plan_validator.validate_replan(
                decision.updated_steps,
                completed_step_ids=completed_ids,
                tool_calls_used=int(state.get("tool_calls_used", 0)),
                domain_allowed_tools=state.get("enabled_capabilities", []),
                domain_allowed_collections=state.get("knowledge_collections", []),
                budget=budget,
            )

            preserved_steps = [s for s in plan.steps if s.step_id in completed_ids]
            updated_plan = ExecutionPlan(
                goal=plan.goal,
                rationale=decision.rationale or plan.rationale,
                steps=[*preserved_steps, *decision.updated_steps],
            )
            return {
                "plan": updated_plan.model_dump(),
                "replan_count": replan_count,
                "plan_status": PlanStatus.VALIDATED.value,
                "plan_validation_error": None,
            }
        except (PlanExecutionError, PlanValidationError) as exc:
            logger.warning("Replanning aborted: %s", exc)
            return {
                "replan_count": replan_count,
                "plan_status": PlanStatus.FAILED.value,
                "plan_validation_error": str(exc),
            }

    return replan_tasks


def create_final_synthesizer_node(model_gateway: ModelGateway):
    """Node factory producing the final normalized response from multi-step evidence."""

    def synthesize_final_response(state: CognitiveGraphState) -> dict[str, Any]:
        plan_status = state.get("plan_status", PlanStatus.FAILED.value)
        results = [StepResult(**r) for r in state.get("step_results", [])]

        if plan_status == PlanStatus.PENDING_APPROVAL.value:
            pending = next((r for r in reversed(results) if r.requires_approval), None)
            msg = (
                pending.error_message
                if pending and pending.error_message
                else "Execution paused: one or more steps require explicit approval."
            )
            return {
                "response": msg,
                "status": RunStatus.PENDING_APPROVAL.value,
            }

        if plan_status == PlanStatus.DENIED.value:
            denied = next((r for r in reversed(results) if r.status == StepStatus.DENIED), None)
            msg = (
                denied.error_message
                if denied and denied.error_message
                else "Execution was denied by policy."
            )
            return {
                "response": msg,
                "status": RunStatus.DENIED.value,
            }

        if plan_status == PlanStatus.FAILED.value and not any(
            r.status == StepStatus.COMPLETED for r in results
        ):
            return {
                "response": state.get("plan_validation_error")
                or "The multi-step execution plan could not be completed.",
                "status": RunStatus.FAILED.value,
                "error_message": state.get("plan_validation_error"),
            }

        # Build evidence summary from completed steps
        evidence_lines: list[str] = []
        for r in results:
            if r.status in {StepStatus.COMPLETED, StepStatus.SKIPPED}:
                evidence_lines.append(f"[{r.step_id} | {r.step_type.value}]: {r.output}")

        evidence_text = "\n\n".join(evidence_lines) or "No completed step outputs."
        require_citations = bool(state.get("require_citations", False))
        citations = state.get("citations", [])
        citation_instruction = (
            "Cite supporting policy sources inline using [Doc-X] tags."
            if require_citations and citations
            else "Summarize the verified findings clearly."
        )

        budget_note = ""
        final_run_status = RunStatus.COMPLETED.value
        if plan_status in {PlanStatus.BUDGET_EXHAUSTED.value, PlanStatus.FAILED.value}:
            final_run_status = RunStatus.FAILED.value
            budget_note = f"\n\nNote: Execution stopped early ({state.get('plan_validation_error') or plan_status})."

        try:
            model = model_gateway.get_chat_model(
                "general_response",
                permitted_profiles=state.get("permitted_profiles", []),
            )
            sys_prompt = FINAL_SYNTHESIS_SYSTEM_PROMPT.format(
                citation_instruction=citation_instruction,
            )
            user_prompt = (
                f"Original User Request: {state.get('message', '')}\n\n"
                f"Verified Step Evidence:\n{evidence_text}"
            )
            response = model.invoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            text = response.content if hasattr(response, "content") else str(response)
            return {
                "response": f"{str(text).strip()}{budget_note}".strip(),
                "status": final_run_status,
                "model_profile_used": "general_response",
            }
        except Exception as exc:
            logger.error("Final synthesis failed: %s", exc)
            return {
                "response": f"Completed step outputs:\n{evidence_text}{budget_note}",
                "status": final_run_status,
                "error_message": str(exc),
            }

    return synthesize_final_response
