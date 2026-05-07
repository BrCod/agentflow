"""Tests for the AgentFlow engine."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from agentflow.schema import WorkflowSchema, AgentConfig, TaskConfig, FlowConfig, FlowStep, GateConfig
from agentflow.state import FlowState, TaskOutput, PromptTemplate
from agentflow.executor import FlowExecutor
from agentflow.providers import Message, CompletionResult, LLMProvider
from agentflow.context import FileSystemContextSource
from agentflow.ingestion import (
    TextCleaner,
    JsonNormalizer,
    SchemaValidator,
    PiiFilter,
    IngestionPipeline,
    create_pipeline,
)


# ── Fixtures ──────────────────────────────────────────────────

MINIMAL_WORKFLOW_YAML = textwrap.dedent("""\
    agents:
      - name: writer
        model: gpt-4o-mini
        temperature: 0.7
        system_prompt: You are a writer.
        parameters:
          max_tokens: 500
          timeout_seconds: 30

    tasks:
      - name: write
        agent: writer
        prompt: Write about {{ topic }}
        outputs:
          content: text
        retry_on_error: 1
        timeout_seconds: 30

    flow:
      name: test_flow
      steps:
        - task: write
""")

WORKFLOW_WITH_GATE_YAML = textwrap.dedent("""\
    agents:
      - name: writer
        model: gpt-4o-mini
        temperature: 0.7
        system_prompt: You are a writer.
        parameters:
          max_tokens: 500
          timeout_seconds: 30
      - name: reviewer
        model: gpt-4o-mini
        temperature: 0.2
        system_prompt: You are a reviewer.
        parameters:
          max_tokens: 200
          timeout_seconds: 30
      - name: editor
        model: gpt-4o-mini
        temperature: 0.5
        system_prompt: You are an editor.
        parameters:
          max_tokens: 500
          timeout_seconds: 30

    tasks:
      - name: write_draft
        agent: writer
        prompt: Write about {{ topic }}
        outputs:
          content: text

      - name: review_draft
        agent: reviewer
        prompt: Review {{ write_draft.content }}
        outputs:
          score: number
          feedback: text

      - name: edit_draft
        agent: editor
        prompt: Edit {{ write_draft.content }}
        outputs:
          content: text

    flow:
      name: gated_flow
      steps:
        - task: write_draft
        - task: review_draft
          gate:
            condition: "review_draft.score >= 70"
            on_fail: write_draft
            max_retries: 2
        - task: edit_draft
""")


@pytest.fixture
def minimal_workflow(tmp_path: Path) -> Path:
    f = tmp_path / "minimal.yaml"
    f.write_text(MINIMAL_WORKFLOW_YAML)
    return f


@pytest.fixture
def gate_workflow(tmp_path: Path) -> Path:
    f = tmp_path / "gated.yaml"
    f.write_text(WORKFLOW_WITH_GATE_YAML)
    return f


# ── Schema tests ──────────────────────────────────────────────

class TestWorkflowSchema:
    def test_parse_minimal(self, minimal_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(minimal_workflow)
        assert schema.flow.name == "test_flow"
        assert len(schema.agents) == 1
        assert len(schema.tasks) == 1
        assert len(schema.flow.steps) == 1

    def test_parse_with_gate(self, gate_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(gate_workflow)
        assert schema.flow.name == "gated_flow"
        assert len(schema.agents) == 3
        assert len(schema.flow.steps) == 3

        # Check gate
        review_step = schema.flow.steps[1]
        assert review_step.gate is not None
        assert review_step.gate.condition == "review_draft.score >= 70"
        assert review_step.gate.on_fail == "write_draft"
        assert review_step.gate.max_retries == 2

    def test_unknown_agent_reference(self, tmp_path: Path) -> None:
        yaml = textwrap.dedent("""\
            agents:
              - name: writer
                model: gpt-4o-mini
                temperature: 0.7
                system_prompt: hello
                parameters:
                  max_tokens: 100
                  timeout_seconds: 10

            tasks:
              - name: write
                agent: nonexistent_agent
                prompt: hi
                outputs:
                  content: text

            flow:
              name: bad_flow
              steps:
                - task: write
        """)
        f = tmp_path / "bad.yaml"
        f.write_text(yaml)
        with pytest.raises(ValueError, match="unknown agent"):
            WorkflowSchema.from_file(f)

    def test_unknown_task_reference(self, tmp_path: Path) -> None:
        yaml = textwrap.dedent("""\
            agents:
              - name: writer
                model: gpt-4o-mini
                temperature: 0.7
                system_prompt: hello
                parameters:
                  max_tokens: 100
                  timeout_seconds: 10

            tasks: []

            flow:
              name: bad_flow
              steps:
                - task: nonexistent_task
        """)
        f = tmp_path / "bad2.yaml"
        f.write_text(yaml)
        with pytest.raises(ValueError, match="unknown task"):
            WorkflowSchema.from_file(f)

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            WorkflowSchema.from_file("nonexistent.yaml")


class TestAgentConfig:
    def test_defaults(self) -> None:
        config = AgentConfig({
            "name": "test",
            "model": "gpt-4",
            "temperature": 0.5,
            "system_prompt": "Hello",
            "parameters": {"max_tokens": 100, "timeout_seconds": 10},
        })
        assert config.name == "test"
        assert config.model == "gpt-4"
        assert config.temperature == 0.5
        assert config.max_tokens == 100
        assert config.timeout_seconds == 10

    def test_minimal_agent(self) -> None:
        config = AgentConfig({
            "name": "test",
            "model": "llama",
            "temperature": 0.7,
            "system_prompt": "",
            "parameters": {},
        })
        assert config.max_tokens == 2000   # default
        assert config.timeout_seconds == 60  # default


# ── State tests ───────────────────────────────────────────────

class TestFlowState:
    def test_task_output(self) -> None:
        out = TaskOutput(task_name="write", raw="Hello world", fields={"content": "Hello world"})
        assert out.get("content") == "Hello world"
        assert out["content"] == "Hello world"
        assert str(out) == "Hello world"

    def test_resolve_context_path(self) -> None:
        state = FlowState()
        state.tasks["write"] = TaskOutput(task_name="write", raw="Draft content", fields={"content": "Draft content", "score": 85})
        state.context = "compressed context text"

        assert state.resolve_context_path("write.content") == "Draft content"
        assert state.resolve_context_path("write.score") == 85
        assert state.resolve_context_path("state.context") == "compressed context text"
        assert state.resolve_context_path("nonexistent.field") == ""

    def test_variables(self) -> None:
        state = FlowState(variables={"topic": "Python", "audience": "beginners"})
        assert state.get_variable("topic") == "Python"
        assert state.get_variable("missing", "default") == "default"
        state.set_variable("tags", ["python", "ai"])
        assert state.variables["tags"] == ["python", "ai"]


class TestPromptTemplate:
    def test_simple_variable(self) -> None:
        tmpl = PromptTemplate("Write about {{ topic }} for {{ audience }}")
        state = FlowState(variables={"topic": "AI", "audience": "devs"})
        assert tmpl.render(state) == "Write about AI for devs"

    def test_task_field_reference(self) -> None:
        tmpl = PromptTemplate("Review: {{ write.content }}")
        state = FlowState()
        state.tasks["write"] = TaskOutput(task_name="write", raw="Hello", fields={"content": "Hello"})
        assert tmpl.render(state) == "Review: Hello"

    def test_score_reference(self) -> None:
        tmpl = PromptTemplate("Score: {{ review.score }}")
        state = FlowState()
        state.tasks["review"] = TaskOutput(task_name="review", raw="Score: 85", fields={"score": 85, "feedback": "Good"})
        assert tmpl.render(state) == "Score: 85"

    def test_missing_variable(self) -> None:
        tmpl = PromptTemplate("Hello {{ name }}!")
        state = FlowState()
        assert tmpl.render(state) == "Hello !"

    def test_no_placeholders(self) -> None:
        tmpl = PromptTemplate("Just plain text")
        state = FlowState()
        assert tmpl.render(state) == "Just plain text"


# ── Executor tests ────────────────────────────────────────────

class TestFlowExecutor:
    async def test_run_simple_flow(self, minimal_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(minimal_workflow)
        provider = AsyncMock(spec=LLMProvider)
        provider.complete = AsyncMock(return_value=CompletionResult(text="Draft content", model="gpt-4"))
        provider.health_check = AsyncMock(return_value=True)

        executor = FlowExecutor(schema, provider)
        state = await executor.run(variables={"topic": "Python"})

        assert "write" in state.tasks
        assert state.tasks["write"].raw == "Draft content"
        assert state.variables["topic"] == "Python"

    async def test_run_gated_flow_passes(self, gate_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(gate_workflow)
        provider = AsyncMock(spec=LLMProvider)

        async def mock_complete(*args, **kwargs):
            # First call: write
            # Second call: review with score 85
            # Third call: edit
            call_count = getattr(mock_complete, "_count", 0)
            mock_complete._count = call_count + 1
            if call_count == 0:
                return CompletionResult(text="Draft", model="gpt-4")
            elif call_count == 1:
                return CompletionResult(text="Score: 85\nFeedback: Good", model="gpt-4")
            else:
                return CompletionResult(text="Edited draft", model="gpt-4")

        provider.complete = mock_complete
        provider.health_check = AsyncMock(return_value=True)

        executor = FlowExecutor(schema, provider)
        state = await executor.run(variables={"topic": "AI"})

        assert "write_draft" in state.tasks
        assert "review_draft" in state.tasks
        assert "edit_draft" in state.tasks

    async def test_run_gated_flow_fails(self, gate_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(gate_workflow)
        provider = AsyncMock(spec=LLMProvider)

        async def mock_complete(*args, **kwargs):
            call_count = getattr(mock_complete, "_count", 0)
            mock_complete._count = call_count + 1
            if call_count < 3:
                return CompletionResult(text="Draft", model="gpt-4")
            elif call_count == 3:
                # Low score - gate will trigger retry
                return CompletionResult(text="Score: 40\nFeedback: Needs work", model="gpt-4")
            else:
                return CompletionResult(text="Final draft", model="gpt-4")

        provider.complete = mock_complete
        provider.health_check = AsyncMock(return_value=True)

        executor = FlowExecutor(schema, provider)
        state = await executor.run(variables={"topic": "Test"})

        # Should have retries
        assert state.iteration_counts.get("write_draft", 0) >= 1

    async def test_task_failure_with_retry(self, minimal_workflow: Path) -> None:
        schema = WorkflowSchema.from_file(minimal_workflow)
        provider = AsyncMock(spec=LLMProvider)
        provider.complete = AsyncMock(side_effect=RuntimeError("API error"))
        provider.health_check = AsyncMock(return_value=True)

        executor = FlowExecutor(schema, provider)
        with pytest.raises(RuntimeError, match="failed after 2 attempts"):
            await executor.run(variables={"topic": "Test"})

        assert provider.complete.call_count == 2  # retry_on_error=1 + 1 initial


# ── Context tests ─────────────────────────────────────────────

class TestFileSystemContextSource:
    def test_retrieve(self, tmp_path: Path) -> None:
        # Create test files
        (tmp_path / "doc1.txt").write_text("Python is great for AI development")
        (tmp_path / "doc2.md").write_text("JavaScript is popular for web")

        source = FileSystemContextSource(search_dirs=[str(tmp_path)])
        result = asyncio_run(source.retrieve("Python AI"))
        assert "doc1.txt" in result
        assert "Python" in result


# ── Ingestion tests ───────────────────────────────────────────

class TestTextCleaner:
    def test_strip_whitespace(self) -> None:
        t = TextCleaner()
        assert t.transform("  hello  ") == "hello"

    def test_remove_empty_lines(self) -> None:
        t = TextCleaner(remove_empty_lines=True)
        input_text = "line1\n\nline2\n\n\nline3"
        result = t.transform(input_text)
        assert "\n\n" not in result

    def test_max_length(self) -> None:
        t = TextCleaner(max_length=5)
        assert t.transform("hello world") == "hello"

    def test_non_string(self) -> None:
        t = TextCleaner()
        assert t.transform(123) == 123


class TestJsonNormalizer:
    def test_flatten(self) -> None:
        t = JsonNormalizer()
        data = {"Name": "John", "Address": {"Street Name": "Main", "City": "NYC"}}
        result = t.transform(data)
        assert result["name"] == "John"
        assert result["address"]["street_name"] == "Main"

    def test_non_dict(self) -> None:
        t = JsonNormalizer()
        assert t.transform("not a dict") == "not a dict"


class TestSchemaValidator:
    def test_valid(self) -> None:
        t = SchemaValidator(required_fields=["name", "age"])
        data = {"name": "John", "age": 30}
        assert t.transform(data) == data

    def test_invalid(self) -> None:
        t = SchemaValidator(required_fields=["name", "age"])
        data = {"name": "John"}
        with pytest.raises(ValueError, match="Missing required fields"):
            t.transform(data)


class TestPiiFilter:
    def test_email(self) -> None:
        t = PiiFilter()
        result = t.transform("Contact john@example.com for info")
        assert "john@example.com" not in result
        assert "[EMAIL]" in result

    def test_phone(self) -> None:
        t = PiiFilter()
        result = t.transform("Call 555-123-4567")
        assert "555-123-4567" not in result
        assert "[PHONE]" in result

    def test_ip(self) -> None:
        t = PiiFilter()
        result = t.transform("Server at 192.168.1.1")
        assert "192.168.1.1" not in result
        assert "[IP]" in result


class TestIngestionPipeline:
    async def test_pipeline_chain(self) -> None:
        pipeline = IngestionPipeline("test")
        pipeline.add(TextCleaner())
        pipeline.add(PiiFilter())

        result = await pipeline.run("  Contact john@example.com  ")
        assert result.cleaned is not None
        assert "john@example.com" not in result.cleaned
        assert result.metadata["transformers_applied"] == 2


# ── Pipeline factory tests ────────────────────────────────────

class TestPipelineFactory:
    def test_create_text_pipeline(self) -> None:
        p = create_pipeline("text", {"text_clean": True, "remove_empty_lines": True})
        assert len(p.transformers) >= 1

    def test_create_full_pipeline(self) -> None:
        p = create_pipeline("full", {
            "text_clean": True,
            "normalize_json": True,
            "validate_schema": ["name"],
            "filter_pii": True,
        })
        assert len(p.transformers) == 4


# ── Helper ────────────────────────────────────────────────────

def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)
