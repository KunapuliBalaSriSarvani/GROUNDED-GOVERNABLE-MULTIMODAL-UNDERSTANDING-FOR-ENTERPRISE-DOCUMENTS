# Architecture (v6)

```mermaid
flowchart LR
  subgraph Client["Web client (frontend/index.html)"]
    UI[Ask · Documents · Overview · Audit · Team · System]
  end
  subgraph API["FastAPI (backend/app/main.py)"]
    AUTH[Auth: bcrypt + JWT\nworkspace roles]
    UP[Upload → register]
    Q[Query]
    PV[Evidence preview\nmedia tokens]
    AUD[History · export · chain verify]
  end
  subgraph ING["Ingestion (background pool)"]
    T[Text/MD/CSV] --> EU
    P[PDF: pdfplumber\npage boxes, tables, headings] --> EU
    I[Image: Tesseract\nrow rebuild, KPI pairs] --> EU
    A[Audio: faster-whisper\nsegments + timestamps] --> EU
    V[Video: keyframe OCR\n+ soundtrack ASR] --> EU
    EU[(Evidence units\nwith exact locations)]
    EU --> EMB[Optional: BGE-small vectors]
    I -.-> VLM[Optional: AI image description\nflagged, capped]
  end
  subgraph QA["Answering (reasoning/pipeline.py)"]
    S[Scope: role check per document] --> IN[Intent: qa / table / superlative /\nregion / page / document / summary]
    IN --> OOS{Key terms, numbers\nand codes present?}
    OOS -- no --> ABS[Abstain with the missing terms]
    OOS -- yes --> R[Retrieve: BM25 + TF-IDF RRF\n(+ dense, RRF)]
    R --> D[Draft: extractive engine\nor quoted-claim LLM]
    D --> VER[Verify each claim:\nquote exists · entailed (lexical + NLI) ·\nanswers the question · adds information]
    VER --> G[Five-state gate\nτL 0.25 · τH 0.55]
  end
  UI <--> API
  UP --> ING
  Q --> QA
  G --> LOG[(Hash-chained audit log\nSHA-256)]
  EU --> R
  PV --> EU
```

## Evidence unit (the grounding contract)
Every extractor produces `EvidenceUnit`s with these fields:
- `text`
- `modality` and `source_type`
- location fields: `page_number`, `bbox` (PDF points or pixels), `timestamp_start_ms`/`timestamp_end_ms`, `frame_number`
- `section_path`
- `extraction_method` and `extraction_confidence`

Answers can only cite these units. The source viewer renders the cited unit: the PDF page with its box outlined,
the image region, the video frame, or audio playback starting at the segment.

## Release rules
A claim is released only when **all** of the following hold:
1. It cites at least one evidence unit inside the user's scope. Every document is checked against the user's
   workspace role.
2. Its quote occurs in that evidence, so the model cannot quote what is not there.
3. It is entailed by the evidence:
   - lexical entailment (token, number and negation checks);
   - plus, when the semantic layer is on, NLI entailment, with any contradiction acting as a veto;
   - computed answers (tables, superlatives, regions) may not introduce a number absent from the evidence.
4. It answers the question:
   - the share of key terms covered, counting listed business synonyms;
   - the attribute asked for (the "X" in "what is the X of Y") must be present;
   - the claim must add information beyond the question's own words.
5. The gate's average support is at least τL = 0.25. Between 0.25 and 0.55 the answer is shown with a warning.

Before any of this, a question whose key terms, numbers or codes ("Tier 4", "P4", "2035") do not occur in any
selected document is declined, and the reply names the missing terms.

## Multi-tenant model
```mermaid
erDiagram
  USER ||--o{ MEMBERSHIP : has
  WORKSPACE ||--o{ MEMBERSHIP : has
  WORKSPACE ||--o{ DOCUMENT : contains
  DOCUMENT ||--o{ EVIDENCE : yields
  EVIDENCE ||--o| EMBEDDING : "optional vector"
  USER ||--o{ QUERY_HISTORY : asks
  AUDIT_LOG }o--|| WORKSPACE : "scoped to"
```

Roles:

| Role | Can do |
| --- | --- |
| owner / admin | manage members, delete any document, see workspace activity |
| editor | upload, delete own documents |
| viewer | read and ask |

Every user has a private workspace that cannot be shared.

## Failure handling
- **Uploads.** They are validated (type, size, empty file, path traversal), stored, and queued.
- **Processing errors.** A processor exception, a corrupt file or an over-long recording becomes
  `status=failed` with a reason the user can read, and can be retried from the UI.
- **Restarts.** Documents left `processing` by a restart are re-queued on start-up.
- **Optional layers.** Dense retrieval, NLI, the LLM and vision each fall back to the local engine on any error.
  The note is recorded in the audit trail.
- **Unhandled errors** return a JSON message with a reference id and no stack trace. Malformed requests return
  a 422 that names the field.
