"""Unified data model — V2 baseline + V3 improvements."""
from __future__ import annotations
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, List, Literal
from uuid import uuid4
from pydantic import BaseModel, Field

class Modality(str, Enum):
    TEXT="text"; PDF="pdf"; IMAGE="image"; AUDIO="audio"; VIDEO="video"
    WORD="word"; SPREADSHEET="spreadsheet"; SLIDES="slides"

class BoundingBox(BaseModel):
    x0:float; y0:float; x1:float; y1:float
    unit: Literal["pdf_points","pixels"] = "pixels"

class ProcessingWarning(BaseModel):
    code:str; message:str; severity: Literal["info","warning","error"] = "warning"

class EvidenceUnit(BaseModel):
    evidence_id: str = Field(default_factory=lambda: f"ev_{uuid4().hex[:12]}")
    document_id: str; modality: Modality; source_type: str; text: str
    page_number: Optional[int] = None
    bbox: Optional[BoundingBox] = None
    timestamp_start_ms: Optional[int] = None
    timestamp_end_ms: Optional[int] = None
    frame_number: Optional[int] = None
    section_path: Optional[str] = None
    extraction_method: str
    extraction_confidence: Optional[float] = None
    warnings: List[ProcessingWarning] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    def location_str(self) -> str:
        p = []
        if self.page_number is not None:
            p.append(f"{'slide' if self.modality == Modality.SLIDES else 'page'} {self.page_number}")
        if self.bbox and self.modality != Modality.VIDEO:      # a video frame box is the whole frame: time says more
            p.append(f"region [{self.bbox.x0:.0f},{self.bbox.y0:.0f},{self.bbox.x1:.0f},{self.bbox.y1:.0f}]")
        if self.timestamp_start_ms is not None:
            s,e=self.timestamp_start_ms/1000,(self.timestamp_end_ms or self.timestamp_start_ms)/1000
            p.append(f"{s:.1f}s–{e:.1f}s" if e > s else f"at {s:.1f}s")
        if self.frame_number is not None: p.append(f"frame {self.frame_number}")
        if self.section_path: p.append(self.section_path)
        return ", ".join(p) if p else "location unknown"

class DocumentRecord(BaseModel):
    document_id: str = Field(default_factory=lambda: f"doc_{uuid4().hex[:12]}")
    filename:str; modality:Modality; mime_type:str; size_bytes:int; sha256:str
    user_id: str = "default"
    workspace_id: Optional[str] = None
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: Literal["processing","ready","failed"] = "processing"
    evidence_unit_count: int = 0
    processing_warnings: List[ProcessingWarning] = Field(default_factory=list)
    processing_error: Optional[str] = None
    processing_ms: Optional[float] = None

class QueryRequest(BaseModel):
    query:str = Field(min_length=1, max_length=2000); document_ids: Optional[List[str]] = None; top_k: int = Field(default=10, ge=1, le=50)
    workspace_id: Optional[str] = None

class Citation(BaseModel):
    evidence_id:str; document_id:str; filename:str; location:str
    quoted_text:str; entailment_score:float; modality:str
    page_number: Optional[int] = None; timestamp_start_ms: Optional[int] = None
    timestamp_end_ms: Optional[int] = None; source_type: Optional[str] = None
    question: Optional[str] = None

class ClaimVerdict(BaseModel):
    claim_text:str; cited_evidence_ids: List[str]
    entailment_label: Literal["entailed","partially_entailed","not_entailed","no_citation","not_relevant"]
    entailment_score: float
    relevance_score: Optional[float] = None
    origin: Optional[str] = None
    nli_entailment: Optional[float] = None; nli_contradiction: Optional[float] = None
    ai_generated_source: bool = False
    question: Optional[str] = None

class AnswerStatus(str, Enum):
    ANSWERED="answered"; ANSWERED_LOW_CONFIDENCE="answered_low_confidence"
    ABSTAINED_NO_EVIDENCE="abstained_no_evidence"
    ABSTAINED_LOW_CONFIDENCE="abstained_low_confidence"
    ABSTAINED_CONFLICTING="abstained_conflicting_evidence"

class QuestionPart(BaseModel):
    """One question of a multi-question message and what happened to it."""
    question: str; answered: bool = False; answer: str = ""
    reason: Optional[str] = None
    document_ids: List[str] = Field(default_factory=list)


class AnswerResult(BaseModel):
    query_id: str = Field(default_factory=lambda: f"q_{uuid4().hex[:12]}")
    query:str; status:AnswerStatus; answer_text:str
    citations: List[Citation] = Field(default_factory=list)
    claim_verdicts: List[ClaimVerdict] = Field(default_factory=list)
    overall_confidence:float=0.0; retrieved_evidence_count:int=0
    scoped_document_ids: List[str] = Field(default_factory=list)
    latency_ms: Optional[float]=None; provider_used: Optional[str]=None
    intent: Optional[str]=None; gate_explanation: Optional[str]=None
    workspace_id: Optional[str]=None
    parts: List[QuestionPart] = Field(default_factory=list)

class UserRecord(BaseModel):
    user_id: str = Field(default_factory=lambda: f"u_{uuid4().hex[:8]}")
    username:str; password_hash:str; display_name:str=""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
