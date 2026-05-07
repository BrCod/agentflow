"""Ingestion pipeline: data cleansing and transformation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class IngestionResult:
    """Result of an ingestion pipeline execution."""
    original: Any = None
    cleaned: Any = None
    transformed: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class Transformer(ABC):
    """Base class for data transformation steps."""

    @abstractmethod
    def transform(self, data: Any) -> Any:
        ...


# ── Built-in transformers ─────────────────────────────────────

class TextCleaner(Transformer):
    """Cleans raw text: strips whitespace, normalizes encoding, removes noise."""

    def __init__(self, remove_empty_lines: bool = True, max_length: int | None = None) -> None:
        self.remove_empty_lines = remove_empty_lines
        self.max_length = max_length

    def transform(self, data: Any) -> Any:
        if not isinstance(data, str):
            return data

        text = data.strip()

        if self.remove_empty_lines:
            lines = [l for l in text.split("\n") if l.strip()]
            text = "\n".join(lines)

        if self.max_length and len(text) > self.max_length:
            text = text[:self.max_length]

        return text


class JsonNormalizer(Transformer):
    """Normalizes JSON data: flattens nested keys, renames fields."""

    def __init__(self, flatten_depth: int = 2) -> None:
        self.flatten_depth = flatten_depth

    def transform(self, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        return self._flatten(data, depth=self.flatten_depth)

    def _flatten(self, obj: dict, depth: int) -> dict:
        if depth <= 0 or not isinstance(obj, dict):
            return obj

        result = {}
        for key, value in obj.items():
            new_key = str(key).lower().replace(" ", "_")
            if isinstance(value, dict):
                result[new_key] = self._flatten(value, depth - 1)
            elif isinstance(value, list):
                result[new_key] = [
                    self._flatten(item, depth - 1) if isinstance(item, dict) else item
                    for item in value
                ]
            else:
                result[new_key] = value
        return result


class SchemaValidator(Transformer):
    """Validates data against a required schema."""

    def __init__(self, required_fields: list[str]) -> None:
        self.required_fields = required_fields

    def transform(self, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        missing = [f for f in self.required_fields if f not in data]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        return data


class PiiFilter(Transformer):
    """Basic PII removal from text data."""

    def __init__(self) -> None:
        import re
        self.patterns = [
            (re.compile(r'\b[\w.-]+@[\w.-]+\.\w+\b'), '[EMAIL]'),       # emails
            (re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'), '[PHONE]'),  # phone numbers
            (re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'), '[IP]'),  # IPs
        ]

    def transform(self, data: Any) -> Any:
        if not isinstance(data, str):
            return data

        for pattern, replacement in self.patterns:
            data = pattern.sub(replacement, data)
        return data


# ── Pipeline ──────────────────────────────────────────────────

class IngestionPipeline:
    """Chains transformers together for data ingestion."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self.transformers: list[Transformer] = []

    def add(self, transformer: Transformer) -> IngestionPipeline:
        self.transformers.append(transformer)
        return self

    async def run(self, data: Any) -> IngestionResult:
        result = IngestionResult(original=data)

        # Clean phase
        cleaned = data
        for t in self.transformers:
            try:
                cleaned = t.transform(cleaned)
            except Exception as e:
                result.errors.append(f"Transformer {type(t).__name__} failed: {e}")

        result.cleaned = cleaned
        result.transformed = cleaned
        result.metadata["pipeline"] = self.name
        result.metadata["transformers_applied"] = len(self.transformers)

        return result


# ── Pipeline factory ──────────────────────────────────────────

def create_pipeline(name: str, config: dict[str, Any]) -> IngestionPipeline:
    """Build an ingestion pipeline from a config dict."""
    pipeline = IngestionPipeline(name=name)

    if config.get("text_clean", True):
        pipeline.add(TextCleaner(
            remove_empty_lines=config.get("remove_empty_lines", True),
            max_length=config.get("max_length"),
        ))

    if config.get("normalize_json", False):
        pipeline.add(JsonNormalizer(flatten_depth=config.get("flatten_depth", 2)))

    if config.get("validate_schema"):
        pipeline.add(SchemaValidator(config["validate_schema"]))

    if config.get("filter_pii", False):
        pipeline.add(PiiFilter())

    return pipeline
