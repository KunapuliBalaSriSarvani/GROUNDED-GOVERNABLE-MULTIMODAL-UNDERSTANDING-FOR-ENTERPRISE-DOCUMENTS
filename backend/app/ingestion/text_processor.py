"""Text processor: markdown headers, paragraph & sentence chunking, offset retention."""
from __future__ import annotations
import re
from app.schemas import EvidenceUnit, Modality
from app.ingestion.base import ModalityProcessor, ProcessorResult

_H = re.compile(r"^(#{1,6})\s+(.*)$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

class TextProcessor(ModalityProcessor):
    name = "text"

    def process(self, fp: str, doc_id: str) -> ProcessorResult:
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()

        units: list[EvidenceUnit] = []
        hs: list[str] = []

        # Split into initial paragraphs
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if not paragraphs:
            return ProcessorResult(evidence_units=[])

        chunk_idx = 0
        for para in paragraphs:
            # Check for markdown heading
            m = _H.match(para)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                hs = hs[:level - 1] + [title]
                continue

            current_section = " > ".join(hs) if hs else None

            # If paragraph is long (> 600 chars), split into sentence groups
            if len(para) > 600:
                sentences = _SENTENCE_SPLIT.split(para)
                curr_group = []
                curr_len = 0
                for s in sentences:
                    curr_group.append(s)
                    curr_len += len(s)
                    if curr_len >= 350:
                        chunk_text = " ".join(curr_group).strip()
                        chunk_idx += 1
                        units.append(EvidenceUnit(
                            document_id=doc_id,
                            modality=Modality.TEXT,
                            source_type="text_chunk",
                            text=chunk_text,
                            section_path=current_section,
                            extraction_method="text.sentence_chunker",
                            extraction_confidence=1.0
                        ))
                        curr_group = curr_group[-1:]  # 1-sentence overlap
                        curr_len = len(curr_group[0]) if curr_group else 0
                if curr_group:
                    chunk_text = " ".join(curr_group).strip()
                    if not units or units[-1].text != chunk_text:
                        chunk_idx += 1
                        units.append(EvidenceUnit(
                            document_id=doc_id,
                            modality=Modality.TEXT,
                            source_type="text_chunk",
                            text=chunk_text,
                            section_path=current_section,
                            extraction_method="text.sentence_chunker",
                            extraction_confidence=1.0
                        ))
            else:
                chunk_idx += 1
                units.append(EvidenceUnit(
                    document_id=doc_id,
                    modality=Modality.TEXT,
                    source_type="text_chunk",
                    text=para,
                    section_path=current_section,
                    extraction_method="text.paragraph_chunker",
                    extraction_confidence=1.0
                ))

        return ProcessorResult(evidence_units=units)
