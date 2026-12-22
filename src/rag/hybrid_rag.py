"""Hybrid RAG engine combining Okapi BM25 + dense embeddings via Reciprocal Rank Fusion.

Zero external dependencies out of the box, with a clean `EmbeddingProvider` protocol
so production deployments can plug in Bedrock Titan / OpenAI / BGE embeddings and
Qdrant / pgvector in one line.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Callable, Optional, Protocol

from pydantic import BaseModel, Field

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "what", "when", "where", "which", "who", "with", "can", "i",
        "my", "our", "your", "do", "does", "there", "about", "much", "many",
    }
)


def tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    ]


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rank: int = 1


class EmbeddingProvider(Protocol):
    """Drop-in contract for local or API-based dense embedding models."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class HashingDenseEmbedder:
    """Fast deterministic L2-normalized dense embedder using word + char n-gram hashing.

    Captures partial/morphological similarity (e.g., `pets` / `pet-friendly`,
    `deposit` / `deposits`, minor spelling variations) without external ML packages.
    Swap with Bedrock Titan / OpenAI / SentenceTransformers via `EmbeddingProvider`.
    """

    def __init__(self, dim: int = 256):
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        g_idx, g_sign = self._hash_feature(f"c{n}:{padded[i:i+n]}")
                        vec[g_idx] += g_sign * 0.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class BM25Index:
    """Classic Okapi BM25 sparse lexical retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def build(self, texts: list[str]) -> None:
        self._doc_tokens = []
        self._doc_lengths = []
        self._df = Counter()

        for text in texts:
            toks = tokenize(text)
            tf = Counter(toks)
            self._doc_tokens.append(tf)
            self._doc_lengths.append(len(toks))
            for term in tf:
                self._df[term] += 1

        n = len(texts)
        self._avgdl = (sum(self._doc_lengths) / n) if n else 0.0

    def score(self, query: str) -> list[float]:
        n = len(self._doc_tokens)
        if n == 0:
            return []
        q_tokens = tokenize(query)
        scores = [0.0] * n
        if not q_tokens or self._avgdl == 0.0:
            return scores

        for term in q_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._doc_tokens):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lengths[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


def chunk_document(
    *,
    doc_id: str,
    title: str,
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
    metadata: Optional[dict[str, Any]] = None,
) -> list[DocumentChunk]:
    """Split a long document into overlapping chunks preserving word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space = cleaned.rfind(" ", start, end)
            if space > start + (chunk_size // 2):
                end = space
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#c{idx}",
                    doc_id=doc_id,
                    title=title,
                    content=piece,
                    metadata=dict(metadata or {}),
                )
            )
            idx += 1
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


class HybridRAG:
    """Hybrid retriever fusing BM25 sparse scores and dense vector similarity via RRF."""

    def __init__(
        self,
        embedder: Optional[EmbeddingProvider] = None,
        *,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
        phrase_boost: float = 0.005,
    ):
        self.embedder: EmbeddingProvider = embedder or HashingDenseEmbedder()
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k
        self.phrase_boost = phrase_boost
        self._chunks: list[DocumentChunk] = []
        self._vectors: list[list[float]] = []
        self._bm25 = BM25Index()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        self._chunks.extend(chunks)
        texts = [f"{c.title} {c.content}" for c in self._chunks]
        self._bm25.build(texts)
        self._vectors = self.embedder.embed_texts(texts)

    def add_document(
        self,
        *,
        doc_id: str,
        title: str,
        text: str,
        chunk_size: int = 400,
        overlap: int = 80,
        metadata: Optional[dict[str, Any]] = None,
    ) -> list[DocumentChunk]:
        chunks = chunk_document(
            doc_id=doc_id,
            title=title,
            text=text,
            chunk_size=chunk_size,
            overlap=overlap,
            metadata=metadata,
        )
        self.add_chunks(chunks)
        return chunks

    def search(
        self,
        query: str,
        top_k: int = 3,
        filter_fn: Optional[Callable[[DocumentChunk], bool]] = None,
    ) -> list[RetrievalResult]:
        if not self._chunks or top_k <= 0:
            return []

        eligible = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if filter_fn is None or filter_fn(chunk)
        ]
        if not eligible:
            return []

        bm25_scores = self._bm25.score(query)
        q_vec = self.embedder.embed_texts([query])[0]
        vec_scores = [
            cosine_similarity(q_vec, self._vectors[idx]) for idx in range(len(self._chunks))
        ]

        bm25_ranked = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)
        vec_ranked = sorted(eligible, key=lambda i: vec_scores[i], reverse=True)

        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_ranked)}
        vec_rank = {idx: r + 1 for r, idx in enumerate(vec_ranked)}

        query_lower = query.strip().lower()
        fused: list[tuple[int, float]] = []
        for idx in eligible:
            score = (
                self.bm25_weight / (self.rrf_k + bm25_rank[idx])
                + self.vector_weight / (self.rrf_k + vec_rank[idx])
            )
            if query_lower and query_lower in self._chunks[idx].content.lower():
                score += self.phrase_boost
            fused.append((idx, score))

        fused.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievalResult] = []
        for rank, (idx, rrf_score) in enumerate(fused[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk=self._chunks[idx],
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vec_scores[idx], 4),
                    rrf_score=round(rrf_score, 6),
                    rank=rank,
                )
            )
        return results

    @staticmethod
    def format_context(results: list[RetrievalResult]) -> str:
        if not results:
            return ""
        lines = ["<retrieved_context>"]
        for item in results:
            lines.append(
                f"[{item.chunk.doc_id} | {item.chunk.title}]: {item.chunk.content}"
            )
        lines.append("</retrieved_context>")
        return "\n".join(lines)


def create_default_policy_rag() -> HybridRAG:
    """Build the default DLF Rose Properties policy knowledge base."""
    rag = HybridRAG()
    docs = [
        (
            "lease_terms",
            "Standard Lease Terms",
            "Standard lease term is 12 months. A 6-month short-term lease option is "
            "available for an additional Rs 10000 per month. Early lease termination "
            "requires 60 days written notice and a break fee equal to 1 month rent.",
            {"category": "lease"},
        ),
        (
            "security_deposit",
            "Security Deposit & Move-Out",
            "Security deposit is 1 month's rent, collected at lease signing. It is "
            "refundable within 30 days after move-out inspection, minus documented "
            "damage repairs beyond normal wear and tear.",
            {"category": "deposit"},
        ),
        (
            "pet_policy",
            "Pet Policy & Fees",
            "Max 2 pets are allowed in pet-friendly units only. Pet fee is Rs 5000 "
            "non-refundable plus Rs 1000 per month pet rent. Vaccination records are "
            "required before move-in.",
            {"category": "pets"},
        ),
        (
            "quiet_hours",
            "Quiet Hours & Guests",
            "Community quiet hours are strictly 11:00 PM to 7:00 AM daily. Overnight "
            "guests may stay up to 7 consecutive nights without management registration.",
            {"category": "community"},
        ),
        (
            "rent_late_fees",
            "Rent Due Date & Late Fees",
            "Rent due date is the 1st of each month. A grace period runs through the "
            "5th; a Rs 1500 late fee applies after the 5th of the month.",
            {"category": "billing"},
        ),
        (
            "maintenance_sla",
            "Maintenance Response SLA",
            "Emergency work orders (active leaks, gas smell, electrical hazard) are "
            "escalated immediately and require property manager approval when priority "
            "is emergency or estimated cost exceeds $500. Routine requests are resolved "
            "within 48 hours.",
            {"category": "maintenance"},
        ),
        (
            "parking_amenities",
            "Parking & Amenities",
            "Each unit includes 1 reserved covered parking spot. Additional visitor "
            "parking passes are issued by the front desk. Gym and pool hours are 6:00 AM "
            "to 10:00 PM daily.",
            {"category": "amenities"},
        ),
    ]
    for doc_id, title, text, meta in docs:
        rag.add_document(doc_id=doc_id, title=title, text=text, metadata=meta)
    return rag
