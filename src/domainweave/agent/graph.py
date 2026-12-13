"""LangGraph definition for the Cognitive Core (Tools, RAG, Planning & Multi-Agent)."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from domainweave.agent.nodes import (
    create_context_retriever_node,
    create_final_synthesizer_node,
    create_intent_analyzer_node,
    create_outcome_evaluator_node,
    create_plan_validator_node,
    create_replan_node,
    create_response_generator_node,
    create_step_executor_node,
    create_supervisor_dispatch_node,
    create_task_planner_node,
    create_tool_execution_node,
    create_tool_proposal_node,
    create_tool_response_generator_node,
    handle_unsupported_action,
    route_request,
)
from domainweave.agent.schemas import CognitiveGraphState, RouteChoice
from domainweave.agents.dispatcher import AgentDispatcher
from domainweave.agents.registry import AgentRegistry
from domainweave.agents.supervisor import AgentSupervisor
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway
from domainweave.planning.evaluator import OutcomeEvaluator
from domainweave.planning.executor import StepExecutor
from domainweave.planning.planner import TaskPlanner
from domainweave.planning.schemas import PlanStatus
from domainweave.planning.validator import PlanValidator
from domainweave.tools.audit import AuditSink
from domainweave.tools.executor import ToolExecutor
from domainweave.tools.policy import PolicyEngine
from domainweave.tools.registry import ToolRegistry
from domainweave.tools.schemas import ToolExecutionStatus


def route_decision(state: CognitiveGraphState) -> str:
    """Conditional edge decider after route_request."""
    route = state.get("route", RouteChoice.UNSUPPORTED_ACTION.value)
    if route == RouteChoice.GENERATE_RESPONSE.value:
        return "generate_response"
    if route == RouteChoice.RETRIEVE_AND_GENERATE.value:
        return "retrieve_context"
    if route == RouteChoice.EXECUTE_TOOL.value:
        return "propose_tool"
    if route == RouteChoice.MULTI_STEP_PLAN.value:
        return "plan_tasks"
    return "handle_unsupported"


def tool_proposal_decision(state: CognitiveGraphState) -> str:
    """Decides whether to execute a single tool or end after proposal."""
    tool_name = state.get("tool_name")
    if tool_name and tool_name != "none":
        return "execute_tool"
    return END


def tool_execution_decision(state: CognitiveGraphState) -> str:
    """Decides whether to synthesize response or end after single tool execution."""
    status = state.get("tool_execution_status")
    if status == ToolExecutionStatus.SUCCESS.value:
        return "generate_tool_response"
    return END


def _next_orchestration_node(state: CognitiveGraphState) -> str:
    """Use multi-agent Supervisor when domain has allowed_agents; else M6 StepExecutor."""
    if state.get("allowed_agents"):
        return "supervisor_dispatch"
    return "execute_next_step"


def plan_validation_decision(state: CognitiveGraphState) -> str:
    """Proceed to execution only if the plan passed deterministic validation."""
    if state.get("plan_status") == PlanStatus.VALIDATED.value:
        return _next_orchestration_node(state)
    return "synthesize_final_response"


def step_evaluation_decision(state: CognitiveGraphState) -> str:
    """Control the execution loop: continue, replan, or synthesize final output."""
    plan_status = state.get("plan_status")
    if plan_status == PlanStatus.IN_PROGRESS.value:
        return _next_orchestration_node(state)
    if plan_status == "needs_replan":
        return "replan_tasks"
    return "synthesize_final_response"


def replan_decision(state: CognitiveGraphState) -> str:
    """After replanning, execute new validated steps or stop at synthesis."""
    if state.get("plan_status") == PlanStatus.VALIDATED.value:
        return _next_orchestration_node(state)
    return "synthesize_final_response"


def build_cognitive_graph(
    model_gateway: ModelGateway,
    tool_registry: ToolRegistry | None = None,
    tool_executor: ToolExecutor | None = None,
    knowledge_store: ChromaKnowledgeStore | None = None,
    retriever: KnowledgeRetriever | None = None,
    task_planner: TaskPlanner | None = None,
    plan_validator: PlanValidator | None = None,
    step_executor: StepExecutor | None = None,
    outcome_evaluator: OutcomeEvaluator | None = None,
    agent_registry: AgentRegistry | None = None,
    agent_dispatcher: AgentDispatcher | None = None,
    audit_sink: AuditSink | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Constructs and compiles the Cognitive Core LangGraph."""
    registry = tool_registry or ToolRegistry()
    sink = audit_sink or AuditSink()
    executor = tool_executor or ToolExecutor(
        registry=registry,
        policy_engine=PolicyEngine(),
        audit_sink=sink,
    )

    planner = task_planner or TaskPlanner(
        model_gateway=model_gateway,
        tool_registry=registry,
    )
    validator = plan_validator or PlanValidator(tool_registry=registry)
    m_step_executor = step_executor or StepExecutor(
        model_gateway=model_gateway,
        tool_registry=registry,
        tool_executor=executor,
        knowledge_store=knowledge_store,
        retriever=retriever,
    )
    evaluator = outcome_evaluator or OutcomeEvaluator(model_gateway=model_gateway)

    a_registry = agent_registry or AgentRegistry()
    dispatcher = agent_dispatcher or AgentDispatcher(
        agent_registry=a_registry,
        audit_sink=sink,
    )
    supervisor = AgentSupervisor(
        agent_registry=a_registry,
        tool_registry=registry,
    )

    graph = StateGraph(CognitiveGraphState)

    # 1. Existing simple / tool / RAG nodes
    graph.add_node("analyze_intent", create_intent_analyzer_node(model_gateway))
    graph.add_node("route_request", route_request)
    graph.add_node(
        "retrieve_context",
        create_context_retriever_node(
            model_gateway=model_gateway,
            knowledge_store=knowledge_store,
            retriever=retriever,
        ),
    )
    graph.add_node("generate_response", create_response_generator_node(model_gateway))
    graph.add_node("handle_unsupported", handle_unsupported_action)
    graph.add_node(
        "propose_tool",
        create_tool_proposal_node(model_gateway=model_gateway, tool_registry=registry),
    )
    graph.add_node("execute_tool", create_tool_execution_node(executor))
    graph.add_node(
        "generate_tool_response",
        create_tool_response_generator_node(model_gateway),
    )

    # 2. Multi-step & Multi-agent orchestration nodes (Milestones 6 & 7)
    graph.add_node("plan_tasks", create_task_planner_node(planner))
    graph.add_node("validate_plan", create_plan_validator_node(validator))
    graph.add_node("execute_next_step", create_step_executor_node(m_step_executor))
    graph.add_node(
        "supervisor_dispatch",
        create_supervisor_dispatch_node(
            supervisor=supervisor,
            dispatcher=dispatcher,
            step_executor=m_step_executor,
        ),
    )
    graph.add_node("evaluate_step_outcome", create_outcome_evaluator_node(evaluator))
    graph.add_node("replan_tasks", create_replan_node(planner, validator))
    graph.add_node("synthesize_final_response", create_final_synthesizer_node(model_gateway))

    # 3. Entry & Router edges
    graph.add_edge(START, "analyze_intent")
    graph.add_edge("analyze_intent", "route_request")

    graph.add_conditional_edges(
        "route_request",
        route_decision,
        {
            "generate_response": "generate_response",
            "retrieve_context": "retrieve_context",
            "propose_tool": "propose_tool",
            "plan_tasks": "plan_tasks",
            "handle_unsupported": "handle_unsupported",
        },
    )

    # 4. RAG & Single-tool paths
    graph.add_edge("retrieve_context", "generate_response")
    graph.add_conditional_edges(
        "propose_tool",
        tool_proposal_decision,
        {"execute_tool": "execute_tool", END: END},
    )
    graph.add_conditional_edges(
        "execute_tool",
        tool_execution_decision,
        {"generate_tool_response": "generate_tool_response", END: END},
    )

    # 5. Multi-step & Supervisor orchestration loop
    graph.add_edge("plan_tasks", "validate_plan")
    graph.add_conditional_edges(
        "validate_plan",
        plan_validation_decision,
        {
            "execute_next_step": "execute_next_step",
            "supervisor_dispatch": "supervisor_dispatch",
            "synthesize_final_response": "synthesize_final_response",
        },
    )
    graph.add_edge("execute_next_step", "evaluate_step_outcome")
    graph.add_edge("supervisor_dispatch", "evaluate_step_outcome")
    graph.add_conditional_edges(
        "evaluate_step_outcome",
        step_evaluation_decision,
        {
            "execute_next_step": "execute_next_step",
            "supervisor_dispatch": "supervisor_dispatch",
            "replan_tasks": "replan_tasks",
            "synthesize_final_response": "synthesize_final_response",
        },
    )
    graph.add_conditional_edges(
        "replan_tasks",
        replan_decision,
        {
            "execute_next_step": "execute_next_step",
            "supervisor_dispatch": "supervisor_dispatch",
            "synthesize_final_response": "synthesize_final_response",
        },
    )

    # 6. Terminal edges
    graph.add_edge("generate_response", END)
    graph.add_edge("handle_unsupported", END)
    graph.add_edge("generate_tool_response", END)
    graph.add_edge("synthesize_final_response", END)

    return graph.compile(checkpointer=checkpointer)
