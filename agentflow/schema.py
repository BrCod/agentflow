from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any


class WorkflowSchema:
    """Parsed and validated workflow schema from a YAML file."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._raw = data
        self.agents: list[AgentConfig] = [AgentConfig(a) for a in data.get("agents", [])]
        self.tasks: list[TaskConfig] = [TaskConfig(t) for t in data.get("tasks", [])]
        self.context_config: ContextConfig | None = None
        if "context" in data and data["context"].get("enabled"):
            self.context_config = ContextConfig(data["context"])
        self.flow: FlowConfig = FlowConfig(data["flow"])

        # Build lookup maps
        self._agent_map: dict[str, AgentConfig] = {a.name: a for a in self.agents}
        self._task_map: dict[str, TaskConfig] = {t.name: t for t in self.tasks}

        self._validate()

    # ── validation ──────────────────────────────────────────────

    def _validate(self) -> None:
        errors: list[str] = []

        # Every task must reference a known agent
        for task in self.tasks:
            if task.agent not in self._agent_map:
                errors.append(f"Task '{task.name}' references unknown agent '{task.agent}'")

        # Flow steps must reference known tasks
        for step in self.flow.steps:
            if step.task not in self._task_map:
                errors.append(f"Flow step references unknown task '{step.task}'")

        # Gate conditions reference known tasks
        for step in self.flow.steps:
            if step.gate:
                gate = step.gate
                if gate.on_fail:
                    fail_task = gate.on_fail
                    # Support special directive "retry_from_<task>" pattern
                    if not fail_task.startswith("retry_from_") and fail_task not in self._task_map:
                        errors.append(f"Gate references unknown task '{fail_task}'")

        if errors:
            raise ValueError(f"Invalid workflow schema:\n" + "\n".join(f"  - {e}" for e in errors))

    # ── lookup helpers ──────────────────────────────────────────

    def get_agent(self, name: str) -> AgentConfig:
        return self._agent_map[name]

    def get_task(self, name: str) -> TaskConfig:
        return self._task_map[name]

    @classmethod
    def from_file(cls, path: str | Path) -> WorkflowSchema:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Workflow file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Workflow file must contain a YAML mapping: {p}")
        return cls(data)


class AgentConfig:
    """Configuration for a single agent (LLM instance)."""

    __slots__ = ("name", "model", "temperature", "system_prompt", "max_tokens", "timeout_seconds")

    def __init__(self, data: dict[str, Any]) -> None:
        self.name: str = data["name"]
        self.model: str = data["model"]
        self.temperature: float = data.get("temperature", 0.7)
        self.system_prompt: str = data.get("system_prompt", "")
        params = data.get("parameters", {})
        self.max_tokens: int = params.get("max_tokens", 2000)
        self.timeout_seconds: int = params.get("timeout_seconds", 60)


class TaskConfig:
    """Configuration for a single task within a workflow."""

    __slots__ = ("name", "agent", "prompt", "outputs", "retry_on_error", "timeout_seconds")

    def __init__(self, data: dict[str, Any]) -> None:
        self.name: str = data["name"]
        self.agent: str = data["agent"]
        self.prompt: str = data["prompt"]
        self.outputs: dict[str, str] = data.get("outputs", {"content": "text"})
        self.retry_on_error: int = data.get("retry_on_error", 0)
        self.timeout_seconds: int = data.get("timeout_seconds", 60)


class FlowStep:
    """A single step in the flow definition."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.task: str = data["task"]
        self.gate: GateConfig | None = None
        if "gate" in data:
            self.gate = GateConfig(data["gate"])


class GateConfig:
    """A gate that controls conditional branching in the flow."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.condition: str = data["condition"]
        self.on_fail: str | None = data.get("on_fail")
        self.max_retries: int = data.get("max_retries", 1)
        # Legacy fields (for backwards compat)
        self._passes: list[dict[str, Any]] = data.get("passes", [])
        self._fails: list[dict[str, Any]] = data.get("fails", [])

    @property
    def passes(self) -> list[FlowStep]:
        return [FlowStep(p) for p in self._passes]

    @property
    def fails(self) -> list[FlowStep]:
        return [FlowStep(f) for f in self._fails]


class ContextConfig:
    """Configuration for the context plane (retrieval + compression)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.enabled: bool = data.get("enabled", True)
        self.sources: list[ContextSource] = [ContextSource(s) for s in data.get("sources", [])]
        self.compressor: CompressorConfig | None = None
        if "compressor" in data:
            self.compressor = CompressorConfig(data["compressor"])
        self.output_save_as: str = data.get("output", {}).get("save_as", "state.context")


class ContextSource:
    """A single context retrieval source."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.name: str = data["name"]
        self.type: str = data["type"]  # vector_db, file_system, http_api, etc.
        self.query_template: str = data.get("query_template", "")
        self.top_k: int = data.get("top_k", 10)
        # Source-specific extras
        self.index: str | None = data.get("index")
        self.timestamp_field: str | None = data.get("timestamp_field")
        self.recency_weight: float | None = data.get("recency_weight")


class CompressorConfig:
    """Configuration for context compression."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.agent: str = data["agent"]
        self.max_tokens: int = data.get("max_tokens", 1500)
        self.rules: list[str] = data.get("rules", [])


class FlowConfig:
    """The flow definition: steps, gates, loops."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.name: str = data["name"]
        self.description: str = data.get("description", "")
        self.steps: list[FlowStep] = [FlowStep(s) for s in data.get("steps", [])]
