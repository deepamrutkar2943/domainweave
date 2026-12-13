"""Knowledge Research Agent — read-only specialist LangGraph subgraph.

Responsibilities:
- Runs inside its own isolated KnowledgeAgentState.
- Uses existing KnowledgeRetriever / ChromaKnowledgeStore (Milestone 5B).
- Synthesizes evidence without inventing citations or unsupported facts.
- Never invokes tools or modifies permissions/configuration.
"""

from __future__ import annotations

import logging
import time
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from domainweave.agents.schemas import (
    AgentDefinition,
    AgentExecutionLimits,
    AgentExecutionStatus,
    AgentResult,
    AgentTask,
)
from domainweave.knowledge.retriever import KnowledgeRetriever
from domainweave.knowledge.store import ChromaKnowledgeStore
from domainweave.models.gateway import ModelGateway

logger = logging.getLogger("domainweave.agents.specialists.knowledge")

KNOWLEDGE_RESEARCH_AGENT_ID = "knowledge_research_agent"

KNOWLEDGE_SYNTHESIS_PROMPT = """You are the Knowledge Research Specialist.
Answer the research question concisely using ONLY the retrieved evidence below.
If the evidence does not cover the question, state that clearly.
Never invent citations or external facts. Cite sources using their exact tags (e.g. [Doc-1]).

Retrieved Evidence:
{evidence}
"""


class KnowledgeAgentState(TypedDict, total=False):
    """Isolated internal state for the Knowledge Research Agent subgraph."""

    task_id: str
    parent_execution_id: str
    domain_id: str
    tenant_id: str | None
    query: str
    collections: list[str]
    domain_allowed_collections: list[str]
    permitted_profiles: list[str]
    approved_model_profile: str
    use_llm_synthesis: bool

    # Internal & Output fields
    retrieved_text: str
    evidence_references: list[dict[str, Any]]
    answer: str
    error_message: str | None
    agent_result: dict[str, Any]


def create_knowledge_agent_definition() -> AgentDefinition:
    """Return the trusted AgentDefinition for the Knowledge Research Agent."""
    return AgentDefinition(
        agent_id=KNOWLEDGE_RESEARCH_AGENT_ID,
        name="Knowledge Research Agent",
        description="Read-only specialist that retrieves and summarizes domain knowledge with citations.",
        supported_task_types=["knowledge_lookup"],
        permitted_domains=["*"],
        approved_model_profile="general_response",
        allowed_tool_names=[],
        enabled=True,
        execution_limits=AgentExecutionLimits(
            max_invocations_per_run=5,
            max_retries=1,
            timeout_seconds=45.0,
        ),
    )


def build_knowledge_agent_subgraph(
    *,
    model_gateway: ModelGateway,
    knowledge_store: ChromaKnowledgeStore | None = None,
    retriever: KnowledgeRetriever | None = None,
    use_llm_synthesis: bool = True,
):
    """Compile the Knowledge Research Agent as an isolated LangGraph subgraph."""

    def retrieve_evidence(state: KnowledgeAgentState) -> dict[str, Any]:
        domain_allowed = state.get("domain_allowed_collections", [])
        requested = state.get("collections") or domain_allowed
        scoped_collections = [c for c in requested if c in domain_allowed]

        if not scoped_collections or (retriever is None and knowledge_store is None):
            return {
                "retrieved_text": "",
                "evidence_references": [],
                "error_message": (
                    None if scoped_collections else "No authorized knowledge collections available."
                ),
            }

        try:
            active_retriever = retriever
            if active_retriever is None:
                assert knowledge_store is not None
                embeddings = model_gateway.get_embeddings_model(
                    "embeddings",
                    permitted_profiles=state.get("permitted_profiles") or None,
                )
                active_retriever = KnowledgeRetriever(
                    store=knowledge_store,
                    embeddings=embeddings,
                )

            retrieved = active_retriever.retrieve(
                domain_id=state.get("domain_id", ""),
                query=state.get("query", ""),
                allowed_collections=scoped_collections,
                tenant_id=state.get("tenant_id"),
            )
            citations = [
                c.model_dump() for c in KnowledgeRetriever.build_citations(retrieved.results)
            ]
            return {
                "retrieved_text": retrieved.formatted_text,
                "evidence_references": citations,
                "error_message": None,
            }
        except Exception as exc:
            logger.warning("Knowledge agent retrieval failed: %s", exc)
            return {
                "retrieved_text": "",
                "evidence_references": [],
                "error_message": f"Knowledge retrieval error: {exc}",
            }

    def synthesize_evidence(state: KnowledgeAgentState) -> dict[str, Any]:
        started = time.monotonic()
        task_id = state.get("task_id", "")
        retrieved_text = state.get("retrieved_text", "")
        citations = state.get("evidence_references", [])
        error_msg = state.get("error_message")

        if error_msg and not retrieved_text:
            result = AgentResult(
                task_id=task_id,
                agent_id=KNOWLEDGE_RESEARCH_AGENT_ID,
                status=AgentExecutionStatus.FAILED,
                error_message=error_msg,
                metadata={"duration_ms": (time.monotonic() - started) * 1000},
            )
            return {"agent_result": result.model_dump()}

        if not retrieved_text:
            result = AgentResult(
                task_id=task_id,
                agent_id=KNOWLEDGE_RESEARCH_AGENT_ID,
                status=AgentExecutionStatus.COMPLETED,
                structured_result={
                    "summary": "No matching documents found in permitted knowledge collections.",
                    "raw_context": "",
                },
                evidence_references=[],
                warnings=["No relevant evidence chunks met similarity threshold."],
                metadata={"duration_ms": (time.monotonic() - started) * 1000},
            )
            return {"agent_result": result.model_dump()}

        summary = retrieved_text
        profile = state.get("approved_model_profile", "general_response")
        warnings: list[str] = []

        if state.get("use_llm_synthesis", use_llm_synthesis):
            try:
                model = model_gateway.get_chat_model(
                    profile,
                    permitted_profiles=state.get("permitted_profiles") or None,
                )
                resp = model.invoke(
                    [
                        SystemMessage(
                            content=KNOWLEDGE_SYNTHESIS_PROMPT.format(evidence=retrieved_text)
                        ),
                        HumanMessage(content=state.get("query", "")),
                    ]
                )
                text = resp.content if hasattr(resp, "content") else str(resp)
                summary = str(text).strip()
            except Exception as exc:
                logger.warning("Knowledge agent LLM synthesis fallback: %s", exc)
                warnings.append("Returned raw evidence because synthesis fallback was triggered.")

        result = AgentResult(
            task_id=task_id,
            agent_id=KNOWLEDGE_RESEARCH_AGENT_ID,
            status=AgentExecutionStatus.COMPLETED,
            structured_result={
                "summary": summary,
                "raw_context": retrieved_text,
            },
            evidence_references=citations,
            warnings=warnings,
            metadata={
                "model_profile_used": profile,
                "citation_count": len(citations),
                "duration_ms": (time.monotonic() - started) * 1000,
            },
        )
        return {"agent_result": result.model_dump()}

    graph = StateGraph(KnowledgeAgentState)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("synthesize_evidence", synthesize_evidence)
    graph.add_edge(START, "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "synthesize_evidence")
    graph.add_edge("synthesize_evidence", END)

    # checkpointer=None so subgraph inherits parent graph checkpointer when present
    return graph.compile(checkpointer=None)


def create_knowledge_agent_runner(
    *,
    model_gateway: ModelGateway,
    knowledge_store: ChromaKnowledgeStore | None = None,
    retriever: KnowledgeRetriever | None = None,
    use_llm_synthesis: bool = True,
):
    """Wrap the compiled Knowledge Research Agent subgraph as an AgentRunner."""
    subgraph = build_knowledge_agent_subgraph(
        model_gateway=model_gateway,
        knowledge_store=knowledge_store,
        retriever=retriever,
        use_llm_synthesis=use_llm_synthesis,
    )

    async def run_knowledge_agent(task: AgentTask) -> AgentResult:
        ctx = task.context
        initial_input: KnowledgeAgentState = {
            "task_id": task.task_id,
            "parent_execution_id": task.parent_execution_id,
            "domain_id": task.requesting_domain,
            "tenant_id": ctx.get("tenant_id"),
            "query": (task.query or task.task_description).strip(),
            "collections": list(task.collections),
            "domain_allowed_collections": list(ctx.get("domain_allowed_collections", [])),
            "permitted_profiles": list(ctx.get("permitted_profiles", [])),
            "approved_model_profile": str(ctx.get("approved_model_profile", "general_response")),
            "use_llm_synthesis": bool(ctx.get("use_llm_synthesis", use_llm_synthesis)),
        }
        final_state = await subgraph.ainvoke(initial_input)
        return AgentResult(**final_state["agent_result"])

    return run_knowledge_agent
