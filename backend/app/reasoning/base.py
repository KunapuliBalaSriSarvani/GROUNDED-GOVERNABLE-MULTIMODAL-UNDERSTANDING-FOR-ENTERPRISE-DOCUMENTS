"""Provider interface shared by every reasoning backend."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
from app.schemas import EvidenceUnit


@dataclass
class DraftClaim:
    text: str
    cited_evidence_ids: List[str]
    # How the claim was produced: extractive | table | superlative | region | document | llm
    origin: str = "extractive"
    # Verbatim span the claim rests on (required for LLM claims, checked by the pipeline)
    quote: Optional[str] = None
    # Sub-question this claim answers (multi-question input); used by the relevance check
    question: Optional[str] = None


@dataclass
class DraftAnswer:
    answer_text: str
    claims: List[DraftClaim]
    raw: str = ""
    notes: List[str] = field(default_factory=list)


class ReasoningProvider(ABC):
    name: str = "base"

    @abstractmethod
    def draft_answer(self, query: str, evidence: List[EvidenceUnit]) -> DraftAnswer: ...


class ProviderConfigError(RuntimeError):
    pass
