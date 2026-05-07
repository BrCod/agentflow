"""High-level API for running workflows programmatically."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentflow.schema import WorkflowSchema
from agentflow.executor import FlowExecutor
from agentflow.state import FlowState
from agentflow.providers import LLMProvider, create_provider


def run_workflow(
    workflow_path: str | Path,
    provider_type: str = "openai",
    provider_kwargs: dict[str, Any] | None = None,
    variables: dict[str, Any] | None = None,
) -> FlowState:
    """Run a workflow from a YAML file.

    Args:
        workflow_path: Path to the YAML workflow file.
        provider_type: One of 'openai', 'ollama', 'openrouter'.
        provider_kwargs: Extra kwargs for the provider constructor.
        variables: Workflow variables (e.g. {'topic': 'Python', 'audience': 'developers'}).

    Returns:
        FlowState with all task outputs.
    """
    schema = WorkflowSchema.from_file(workflow_path)
    provider = create_provider(provider_type, **(provider_kwargs or {}))
    executor = FlowExecutor(schema, provider)
    return executor.run(variables=variables or {})


def dry_run_workflow(workflow_path: str | Path) -> WorkflowSchema:
    """Parse and validate a workflow without executing it.

    Returns the parsed WorkflowSchema.
    """
    return WorkflowSchema.from_file(workflow_path)
