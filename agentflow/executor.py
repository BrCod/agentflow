"""Flow executor: runs tasks in sequence with gate-based branching."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from agentflow.schema import WorkflowSchema, AgentConfig, TaskConfig
from agentflow.state import FlowState, TaskOutput, PromptTemplate
from agentflow.providers import LLMProvider, Message, CompletionResult

logger = logging.getLogger(__name__)


class FlowExecutor:
    """Executes a workflow definition step by step."""

    def __init__(self, schema: WorkflowSchema, provider: LLMProvider) -> None:
        self.schema = schema
        self.provider = provider

    async def run(self, variables: dict[str, Any] | None = None) -> FlowState:
        """Execute the full flow and return the final state."""
        state = FlowState(
            workflow_name=self.schema.flow.name,
            variables=variables or {},
        )

        logger.info("Starting flow: %s", self.schema.flow.name)

        for step in self.schema.flow.steps:
            task_config = self.schema.get_task(step.task)
            state = await self._execute_step(task_config, state)

            if step.gate:
                state = await self._evaluate_gate(step.gate, state)

        state.completed_at = asyncio.get_event_loop().time()
        logger.info("Flow completed: %s", self.schema.flow.name)
        return state

    async def _execute_step(self, task_config: TaskConfig, state: FlowState) -> FlowState:
        """Execute a single task with retries."""
        agent_config = self.schema.get_agent(task_config.agent)
        prompt_template = PromptTemplate(task_config.prompt)
        rendered_prompt = prompt_template.render(state)

        messages = self._build_messages(agent_config.system_prompt, rendered_prompt)

        attempts = 0
        max_attempts = task_config.retry_on_error + 1

        for attempt in range(max_attempts):
            attempts = attempt + 1
            try:
                result = await self.provider.complete(
                    messages=messages,
                    model=agent_config.model,
                    temperature=agent_config.temperature,
                    max_tokens=agent_config.max_tokens,
                    timeout_seconds=min(task_config.timeout_seconds, agent_config.timeout_seconds),
                )
                return self._process_result(task_config, result, state, attempts)
            except Exception as e:
                logger.warning("Task '%s' attempt %d/%d failed: %s",
                               task_config.name, attempts, max_attempts, e)
                if attempt < max_attempts - 1:
                    await asyncio.sleep(min(2 ** attempt, 10))

        raise RuntimeError(f"Task '{task_config.name}' failed after {max_attempts} attempts")

    def _build_messages(self, system_prompt: str, user_prompt: str) -> list[Message]:
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.append(Message(role="user", content=user_prompt))
        return messages

    def _process_result(self, task_config: TaskConfig, result: CompletionResult,
                        state: FlowState, attempts: int) -> FlowState:
        """Parse task output and update state."""
        output = TaskOutput(task_name=task_config.name, raw=result.text)

        # Parse typed outputs (score -> number, etc.)
        for field_name, field_type in task_config.outputs.items():
            value = self._extract_field(result.text, field_name, field_type)
            if value is not None:
                output.fields[field_name] = value

        state.tasks[task_config.name] = output
        state.iteration_counts[task_config.name] = attempts

        logger.info("Task '%s' completed (attempts: %d)", task_config.name, attempts)
        return state

    def _extract_field(self, text: str, field_name: str, field_type: str) -> Any:
        """Extract a typed field from LLM output text."""
        if field_type == "number":
            # Try to find a number in the text
            if field_name == "score":
                match = re.search(r"score[=:]\s*(\d+)", text, re.IGNORECASE)
                if match:
                    return int(match.group(1))
            # Fallback: find first number
            match = re.search(r"\d+", text)
            if match:
                return int(match.group(1))
            return None
        return text

    async def _evaluate_gate(self, gate: Any, state: FlowState) -> FlowState:
        """Evaluate a gate condition and handle branching."""
        condition = gate.condition

        # Parse condition like "review_draft.score >= 60"
        match = re.match(r"(\S+?)\s*(>=|<=|>|<|==|!=)\s*(\d+)", condition)
        if not match:
            logger.warning("Could not parse gate condition: %s", condition)
            return state

        path, op, threshold = match.groups()
        threshold = int(threshold)
        actual = state.resolve_context_path(path)

        if isinstance(actual, (int, float)):
            actual = int(actual)
        else:
            logger.warning("Gate condition value is not numeric: %s = %r", path, actual)
            return state

        passed = self._evaluate_condition(actual, op, threshold)

        if not passed:
            if hasattr(gate, 'on_fail') and gate.on_fail:
                logger.info("Gate failed, retrying from: %s", gate.on_fail)
                # Retry the flow from the specified task
                retry_task = self.schema.get_task(gate.on_fail)
                retry_config = self.schema.get_task(gate.on_fail)
                retry_count = state.iteration_counts.get(gate.on_fail, 0) + 1
                if retry_count <= gate.max_retries:
                    state = await self._execute_step(retry_config, state)
                else:
                    state.errors.append(f"Gate retry exhausted for task '{gate.on_fail}'")
                    logger.error("Gate retry exhausted for task '%s'", gate.on_fail)

        return state

    @staticmethod
    def _evaluate_condition(actual: int, op: str, threshold: int) -> bool:
        ops = {
            ">=": lambda a, t: a >= t,
            "<=": lambda a, t: a <= t,
            ">": lambda a, t: a > t,
            "<": lambda a, t: a < t,
            "==": lambda a, t: a == t,
            "!=": lambda a, t: a != t,
        }
        fn = ops.get(op)
        return fn(actual, threshold) if fn else False
