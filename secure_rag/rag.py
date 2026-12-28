"""A small, dependency-free RAG pipeline.

Retrieval uses TF-IDF + cosine similarity in pure Python so the project runs
anywhere with no API key. In production you would swap `Retriever` for
embeddings + a vector store (FAISS / Chroma / pgvector / Azure AI Search)
and swap the extractive answer step for an LLM call -- the guardrails around
it stay exactly the same.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .guardrails import check_input, check_output, sanitise_retrieved_text

STOPWORDS = {
    "the", "a", "an", "is", "are", "what", "how", "why", "when", "where",
    "who", "do", "does", "can", "i", "you", "to", "of", "in", "on", "for",
    "and", "or", "with", "me", "my", "it", "this", "that",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


@dataclass
class Chunk:
    source: str
    text: str


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


def chunk_text(source: str, text: str, *, max_chars: int = 600) -> list[Chunk]:
    chunks, current = [], ""
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(Chunk(source, current.strip()))
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current.strip():
        chunks.append(Chunk(source, current.strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tf = [Counter(_tokens(c.text)) for c in chunks]
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(len(chunks), 1)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    @classmethod
    def from_folder(cls, folder: str | Path) -> "Retriever":
        chunks: list[Chunk] = []
        for path in sorted(Path(folder).glob("*.txt")):
            chunks += chunk_text(path.name, path.read_text(encoding="utf-8"))
        if not chunks:
            raise ValueError(f"No .txt documents found in {folder}")
        return cls(chunks)

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        return {t: c * self._idf.get(t, 1.0) for t, c in tf.items()}

    def search(self, query: str, *, top_k: int = 3) -> list[Retrieved]:
        q = self._vector(_tokens(query))
        q_norm = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for chunk, tf in zip(self.chunks, self._tf):
            doc = {t: c * self._idf.get(t, 1.0) for t, c in tf.items()}
            d_norm = math.sqrt(sum(v * v for v in doc.values())) or 1.0
            score = sum(q[t] * doc.get(t, 0.0) for t in q) / (q_norm * d_norm)
            scored.append(Retrieved(chunk, round(score, 4)))
        return sorted(scored, key=lambda r: r.score, reverse=True)[:top_k]


@dataclass
class Answer:
    text: str
    blocked: bool = False
    notes: list[str] | None = None
    sources: list[str] | None = None


class SecureRAGAgent:
    """Input guardrails -> retrieval -> sanitised context -> cited answer
    -> output guardrails. Refuses rather than hallucinating."""

    MIN_SCORE = 0.15

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def ask(self, question: str) -> Answer:
        gate = check_input(question)
        if not gate.allowed:
            return Answer(
                "I can't help with that request. " + "; ".join(gate.reasons),
                blocked=True, notes=gate.reasons,
            )

        hits = [h for h in self.retriever.search(gate.cleaned_text)
                if h.score >= self.MIN_SCORE]
        if not hits:
            return Answer(
                "I don't have that information in my documents, so I won't guess.",
                blocked=True, notes=["No retrieved chunk passed the relevance threshold"],
            )

        # Extractive answer: quote the best-matching sentences, with citations.
        # Swap this block for an LLM call that is instructed to answer ONLY
        # from the sanitised context below and to cite [source: filename].
        parts, sources = [], []
        for hit in hits:
            safe = sanitise_retrieved_text(hit.chunk.text)
            sentences = re.split(r"(?<=[.!?])\s+", safe.replace("\n", ". "))
            q_terms = set(_tokens(gate.cleaned_text))
            # Ignore headings/short fragments when a real sentence is available.
            candidates = [s for s in sentences if len(s.strip()) > 50] or sentences
            best = max(candidates,
                       key=lambda s: len(q_terms & set(_tokens(s))), default="")
            if best.strip():
                sentence = best.strip().replace("..", ".")
                if not sentence.endswith((".", "!", "?")):
                    sentence += "."
                parts.append(f"{sentence} [source: {hit.chunk.source}]")
                sources.append(hit.chunk.source)

        draft = " ".join(parts)
        out = check_output(draft, require_citation=True)
        if not out.allowed:
            return Answer("I couldn't produce a safely cited answer.",
                          blocked=True, notes=out.reasons)
        return Answer(out.cleaned_text, notes=gate.reasons + out.reasons, sources=sources)
