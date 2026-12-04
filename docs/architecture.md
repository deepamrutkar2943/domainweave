## Milestone 6: Advanced Agent Orchestration & Planning

### Core Components
1. **Plan Contracts (`domainweave.planning.schemas`)**:
   - Defines `ExecutionPlan`, `PlanStep` (`tool_call`, `knowledge_lookup`, `reasoning`), `StepResult`, `StepEvaluation`, `ReplanDecision`, and `PlanBudget`.
2. **Task Planner & Replanner (`domainweave.planning.planner`)**:
   - Uses `ModelGateway` structured output to decompose complex tasks and propose bounded replans. Never accesses tool callables or registers new tools.
3. **Deterministic Plan Validator (`domainweave.planning.validator`)**:
   - Verifies step and tool budgets, DAG acyclicity (Kahn's topological sort), domain tool/collection allowlists, registered tool definitions, and JSON input schemas before execution begins.
4. **Step Executor (`domainweave.planning.executor`)**:
   - Executes one ready step at a time via `ToolExecutor` (re-checking `PolicyEngine`), `KnowledgeRetriever`, or `ModelGateway` reasoning.
   - Enforces `idempotency_key` deduplication so write operations are never repeated across retries or replans.
5. **Outcome Evaluator (`domainweave.planning.evaluator`)**:
   - Halts immediately without replanning on `PENDING_APPROVAL` or `DENIED`; triggers bounded replanning on recoverable failures within `max_replan_iterations`.
6. **Multi-Step Graph Loop (`domainweave.agent.graph`)**:
   - `route_request` enters `plan_tasks -> validate_plan -> execute_next_step -> evaluate_step_outcome` when `domain.policies.allow_multi_step` is `True` and `is_complex` is `True`, terminating cleanly at `synthesize_final_response`.