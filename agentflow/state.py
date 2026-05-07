from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskOutput:
    """Holds the output of a single task execution."""
    task_name: str
    raw: str = ""
    fields: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str) -> Any:
        """Get a named output field, falling back to raw."""
        return self.fields.get(key, self.raw)

    def __getitem__(self, key: str) -> Any:
        return self.fields.get(key, self.raw)

    def __str__(self) -> str:
        return self.raw


@dataclass
class FlowState:
    """Mutable state that flows through the execution lifecycle."""

    # Task outputs keyed by task name
    tasks: dict[str, TaskOutput] = field(default_factory=dict)

    # Context plane output
    context: str = ""

    # Variables passed into the workflow ({{ topic }}, {{ audience }}, etc.)
    variables: dict[str, Any] = field(default_factory=dict)

    # Metadata
    workflow_name: str = ""
    started_at: str = ""
    completed_at: str = ""
    errors: list[str] = field(default_factory=list)

    # Loop tracking
    iteration_counts: dict[str, int] = field(default_factory=dict)

    def get_task_output(self, task_name: str) -> TaskOutput | None:
        return self.tasks.get(task_name)

    def get_variable(self, key: str, default: str = "") -> str:
        return str(self.variables.get(key, default))

    def set_variable(self, key: str, value: Any) -> None:
        self.variables[key] = value

    # ── context path resolution ────────────────────────────────
    # e.g. "state.context" -> self.context
    #      "step_name.field" -> self.tasks[step_name].fields["field"]

    def resolve_context_path(self, path: str) -> Any:
        """Resolve a dotted path like 'write_draft.content' or 'state.context'."""
        if path == "state.context":
            return self.context

        if "." in path:
            parts = path.split(".", 1)
            task_name = parts[0]
            remainder = parts[1]
            output = self.get_task_output(task_name)
            if output is None:
                return ""
            if remainder == "content":
                return output.raw
            if remainder in output.fields:
                return output.fields[remainder]
            return ""
        return ""


class PromptTemplate:
    """Resolves {{ variable }} and {{ task.field }} placeholders in prompts."""

    _VAR_PATTERN = re.compile(r"\{\{\s*(\S+?)\s*\}\}")

    def __init__(self, template: str) -> None:
        self._template = template

    def render(self, state: FlowState) -> str:
        """Replace all {{ ... }} placeholders with values from state."""
        def _replace(match: re.Match) -> str:
            expr = match.group(1).strip()
            value = self._resolve_expr(expr, state)
            return str(value) if value is not None else ""

        return self._VAR_PATTERN.sub(_replace, self._template)

    @staticmethod
    def _resolve_expr(expr: str, state: FlowState) -> Any:
        """Resolve an expression like 'topic', 'write_draft.content', 'review_draft.score'."""
        expr = expr.strip()

        # Direct variable
        if expr in state.variables:
            return state.variables[expr]

        # Context path: task_name.field or state.context
        if "." in expr:
            return state.resolve_context_path(expr)

        # Direct variable lookup
        return state.variables.get(expr)
