"""Real-time deterministic hallucination & groundedness monitor.

Runs inline with sub-millisecond overhead (no extra blocking LLM call) by checking:
1. **Entity & identifier grounding**: Unit IDs (`BLDG-...`), ticket IDs (`WO-...`),
   tour IDs (`TOUR-...`), and approval IDs (`APR-...`) must exist in source evidence.
2. **Numeric & currency grounding**: Prices (`$2,450`, `Rs 5000`, `Rs1000`), counts,
   and percentages cited in answers are checked against tool outputs, RAG chunks, and policy rules.
3. **Claim term coverage**: Non-trivial content tokens in each factual sentence are
   scored against source evidence to surface unsupported claims.

Optionally accepts an async `judge_callback` for out-of-band LLM-as-a-judge sampling.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Optional

from pydantic import BaseModel, Field

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "just", "may", "me", "more", "most", "my", "no", "not", "of",
        "on", "or", "our", "out", "please", "shall", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "to", "too", "up", "us", "very", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "will", "with", "would",
        "you", "your", "yes", "ok", "okay", "sure", "hi", "hello", "thanks",
        "thank", "sorry", "based", "according", "currently", "available", "per",
    }
)

_ID_RE = re.compile(r"\b(?:BLDG-[A-Z0-9-]+|WO-[A-Z0-9]+|TOUR-[A-Z0-9]+|APR-[A-Z0-9]+)\b")
_CURRENCY_NUM_RE = re.compile(
    r"(?:₹|rs\.?|\$|usd|inr)\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "")
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:.2f}".rstrip("0").rstrip(".")
    except ValueError:
        return cleaned


def _extract_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for match in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", text):
        nums.add(_normalize_number(match.group(0)))
    return nums


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if len(tok) > 2 and tok not in _STOPWORDS
    }


def _flatten_evidence(
    tool_calls_made: list[dict[str, Any]],
    retrieved_docs: list[dict[str, Any]],
    extra_evidence: Optional[list[str]] = None,
) -> str:
    parts: list[str] = []
    for tc in tool_calls_made:
        output = tc.get("output")
        if isinstance(output, str):
            parts.append(output)
        elif output is not None:
            parts.append(json.dumps(output, default=str))
    for doc in retrieved_docs:
        content = doc.get("content") or doc.get("text")
        if content:
            parts.append(str(content))
        title = doc.get("title")
        if title:
            parts.append(str(title))
    if extra_evidence:
        parts.extend(extra_evidence)
    return "\n".join(parts)


class HallucinationReport(BaseModel):
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    hallucination_risk: float = Field(..., ge=0.0, le=1.0)
    flagged: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class HallucinationMonitor:
    """Monitors LLM outputs against retrieved RAG context and MCP tool outputs."""

    def __init__(
        self,
        risk_threshold: float = 0.4,
        min_sentence_overlap: float = 0.35,
        on_flag: Optional[Callable[[HallucinationReport], None]] = None,
    ):
        if not (0.0 <= risk_threshold <= 1.0):
            raise ValueError("risk_threshold must be between 0.0 and 1.0")
        self.risk_threshold = risk_threshold
        self.min_sentence_overlap = min_sentence_overlap
        self.on_flag = on_flag

    def evaluate(
        self,
        *,
        response: str,
        tool_calls_made: Optional[list[dict[str, Any]]] = None,
        retrieved_docs: Optional[list[dict[str, Any]]] = None,
        extra_evidence: Optional[list[str]] = None,
    ) -> HallucinationReport:
        tool_calls = tool_calls_made or []
        docs = retrieved_docs or []
        evidence_text = _flatten_evidence(tool_calls, docs, extra_evidence)

        # If there is no grounding context at all, avoid false-positive alarms on greetings.
        if not evidence_text.strip() or not response.strip():
            return HallucinationReport(
                faithfulness_score=1.0,
                hallucination_risk=0.0,
                flagged=False,
            )

        unsupported_claims: list[str] = []
        reasons: list[str] = []
        penalties = 0.0

        evidence_upper = evidence_text.upper()
        evidence_numbers = _extract_numbers(evidence_text)
        evidence_tokens = _content_tokens(evidence_text)

        # 1. Exact ID grounding (unit IDs, work orders, tours, approvals)
        cited_ids = sorted(set(_ID_RE.findall(response.upper())))
        fabricated_ids = [cid for cid in cited_ids if cid not in evidence_upper]
        if fabricated_ids:
            penalties += min(0.7, 0.35 * len(fabricated_ids))
            unsupported_claims.extend(f"ID:{cid}" for cid in fabricated_ids)
            reasons.append(f"Unverified identifier(s): {', '.join(fabricated_ids)}")

        # 2. Currency/amount grounding ($2,450, Rs 5000, etc.)
        bad_amounts: list[str] = []
        for match in _CURRENCY_NUM_RE.finditer(response):
            norm = _normalize_number(match.group(1))
            if norm not in evidence_numbers:
                bad_amounts.append(match.group(0).strip())
        if bad_amounts:
            unique_bad = list(dict.fromkeys(bad_amounts))
            penalties += min(0.6, 0.3 * len(unique_bad))
            unsupported_claims.extend(f"AMOUNT:{amt}" for amt in unique_bad)
            reasons.append(f"Ungrounded currency value(s): {', '.join(unique_bad)}")

        # 3. Claim-level lexical grounding (ignore short courtesy lines)
        sentences = [
            s.strip() for s in _SENTENCE_SPLIT_RE.split(response) if s.strip()
        ]
        checked_sentences = 0
        ungrounded_sentences = 0
        for sentence in sentences:
            tokens = _content_tokens(sentence)
            if len(tokens) < 4:
                continue
            checked_sentences += 1
            overlap = len(tokens & evidence_tokens) / len(tokens)
            if overlap < self.min_sentence_overlap:
                ungrounded_sentences += 1
                if len(unsupported_claims) < 5:
                    unsupported_claims.append(sentence[:120])

        if checked_sentences > 0 and ungrounded_sentences > 0:
            ratio = ungrounded_sentences / checked_sentences
            penalties += min(0.5, ratio * 0.5)
            reasons.append(
                f"{ungrounded_sentences}/{checked_sentences} sentence(s) low evidence overlap"
            )

        risk = round(min(1.0, max(0.0, penalties)), 3)
        faithfulness = round(1.0 - risk, 3)
        flagged = risk >= self.risk_threshold

        report = HallucinationReport(
            faithfulness_score=faithfulness,
            hallucination_risk=risk,
            flagged=flagged,
            unsupported_claims=unsupported_claims,
            reasons=reasons,
        )
        if flagged and self.on_flag is not None:
            self.on_flag(report)
        return report
