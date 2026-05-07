"""Context plane: pluggable retrieval sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ContextSource(ABC):
    """Base class for context retrieval sources."""

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> str:
        """Retrieve relevant context for the given query. Returns compressed text."""
        ...


# ── Vector DB (Qdrant) source ─────────────────────────────────

class QdrantContextSource(ContextSource):
    def __init__(self, url: str = "http://localhost:6333", api_key: str | None = None) -> None:
        self.url = url
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            from qdrant_client import QdrantClient
            kwargs: dict[str, Any] = {"url": self.url}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._client = QdrantClient(**kwargs)
        return self._client

    async def retrieve(self, query: str, top_k: int = 10, index: str | None = None,
                       timestamp_field: str | None = None, recency_weight: float | None = None,
                       **kwargs) -> str:
        client = self._get_client()
        collection = index or "default"

        # Get embeddings for query (using a simple embedding function)
        embedding = await self._embed(query)

        results = client.query_points(
            collection_name=collection,
            query=embedding,
            limit=top_k,
        )

        # Build text from retrieved points
        texts = []
        for point in results.points:
            payload = point.payload or {}
            score = payload.get("text", "")
            if score:
                texts.append(score)

        return "\n\n".join(texts)

    async def _embed(self, text: str) -> list[float]:
        """Generate embedding for the query."""
        # Could use OpenAI, local model, etc. Default: simple placeholder
        # In practice, integrate with an embedding provider
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key="placeholder")
        resp = await client.embeddings.create(model="text-embedding-3-small", input=text)
        return resp.data[0].embedding


# ── File system source ────────────────────────────────────────

class FileSystemContextSource(ContextSource):
    def __init__(self, search_dirs: list[str] | None = None) -> None:
        self.search_dirs = search_dirs or []

    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> str:
        """Simple keyword-based retrieval from files in search directories."""
        import asyncio
        results: list[tuple[str, float]] = []

        for search_dir in self.search_dirs:
            for fpath in __import__("pathlib").Path(search_dir).rglob("*"):
                if fpath.is_file() and fpath.suffix in (".md", ".txt", ".py", ".yaml", ".json"):
                    try:
                        content = fpath.read_text(encoding="utf-8", errors="ignore")
                        score = self._score(query.lower(), content.lower())
                        if score > 0:
                            results.append((str(fpath), content, score))
                    except Exception:
                        continue

        results.sort(key=lambda x: x[2], reverse=True)
        top_results = results[:top_k]
        return "\n\n".join(f"File: {path}\n{text[:500]}" for path, text, _ in top_results)

    @staticmethod
    def _score(query: str, content: str) -> float:
        """Simple word overlap scoring."""
        query_words = set(query.split())
        content_words = set(content.split())
        overlap = query_words & content_words
        return len(overlap)


# ── HTTP API source ───────────────────────────────────────────

class HttpApiContextSource(ContextSource):
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def retrieve(self, query: str, top_k: int = 10, **kwargs) -> str:
        import httpx
        url = f"{self.base_url}/search"
        params = {"q": query, "k": top_k}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        results = data.get("results", [])
        return "\n\n".join(r.get("content", "") for r in results[:top_k])


# ── Source factory ────────────────────────────────────────────

def create_context_source(source_type: str, **kwargs) -> ContextSource:
    """Create a context source by type name."""
    sources = {
        "vector_db": QdrantContextSource,
        "file_system": FileSystemContextSource,
        "http_api": HttpApiContextSource,
    }
    cls = sources.get(source_type.lower())
    if cls is None:
        raise ValueError(f"Unknown context source type: {source_type}")
    return cls(**kwargs)
