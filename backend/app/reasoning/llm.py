"""Optional LLM drafting through any OpenAI-compatible endpoint (Gemini free tier, Groq, OpenRouter, Ollama, OpenAI...).

Governance rules enforced in code, not only in the prompt:
  * the model sees only the evidence retrieved from the user's selected documents;
  * every claim must name one evidence id and copy a verbatim quote from it;
  * claims whose quote is not found in that evidence are dropped before verification;
  * the answer shown is rebuilt from the surviving claims, so no unquoted sentence reaches the user;
  * any error, timeout or rate limit falls back to the local extractive engine.
"""
from __future__ import annotations
import json, logging, os, re
from typing import Dict, List, Optional
import requests
from app.schemas import EvidenceUnit
from app.reasoning.base import DraftAnswer, DraftClaim, ReasoningProvider, ProviderConfigError
from app.reasoning.extractive import EvidenceSynthesisProvider, usable_units
from app.reasoning import intents as I
from app.reasoning.text_utils import contains_fuzzy

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You answer questions about an organisation's documents using ONLY the evidence given.
Rules:
1. Use only facts stated in the evidence. Never use outside knowledge, never guess, never compute new numbers.
2. If the evidence does not answer the question, return {"answerable": false, "claims": []}.
3. Split the answer into short factual claims. Each claim names exactly one evidence_id and a "quote":
   an exact, contiguous copy of the words in that evidence that support the claim.
4. Keep claims close to the quote's wording. Answer only what was asked.
Return JSON only: {"answerable": true, "claims": [{"text": "...", "evidence_id": "ev_...", "quote": "..."}]}"""


class LLMProvider(ReasoningProvider):
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, model: Optional[str] = None,
                 timeout: float = 30.0, max_units: int = 12, session: Optional[requests.Session] = None):
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not self.api_key:
            raise ProviderConfigError("LLM_API_KEY not set")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or
                         "https://generativelanguage.googleapis.com/v1beta/openai/").rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gemini-flash-latest")
        self.timeout = timeout
        self.max_units = max_units
        self.http = session or requests.Session()
        self.fallback = EvidenceSynthesisProvider()
        self.name = f"llm:{self.model}"

    def draft_answer(self, query: str, evidence: List[EvidenceUnit], intent: Optional[I.Intent] = None,
                     filenames: Optional[Dict[str, str]] = None) -> DraftAnswer:
        intent = intent or I.classify(query)
        # Computations over tables, values and image regions stay deterministic.
        if intent.kind in (I.SUPERLATIVE, I.REGION):
            local = self.fallback.draft_answer(query, evidence, intent, filenames)
            if local.claims:
                return local
        units = usable_units(evidence)[: self.max_units]
        if not units:
            return DraftAnswer("No evidence available.", [], "[abstain]")
        try:
            data = self._call(query, units)
        except Exception as e:  # network, quota, parse - never block the user
            logger.warning("LLM provider failed (%s); using local extractive engine", e)
            out = self.fallback.draft_answer(query, evidence, intent, filenames)
            out.notes.append(f"llm_fallback: {type(e).__name__}")
            return out
        return self._ground(data, units)

    def _call(self, query: str, units: List[EvidenceUnit]) -> dict:
        ev = "\n\n".join(f"[{u.evidence_id}] ({u.modality.value}, {u.location_str()})\n{u.text[:1500]}" for u in units)
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": f"Question: {query}\n\nEvidence:\n{ev}"}],
        }
        r = self.http.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                           headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
        return json.loads(content)

    @staticmethod
    def _ground(data: dict, units: List[EvidenceUnit]) -> DraftAnswer:
        by_id = {u.evidence_id: u for u in units}
        kept, dropped = [], 0
        for c in data.get("claims", []) if data.get("answerable", True) else []:
            eid, quote, text = c.get("evidence_id", ""), (c.get("quote") or "").strip(), (c.get("text") or "").strip()
            u = by_id.get(eid)
            if not (u and quote and text and contains_fuzzy(u.text, quote)):
                dropped += 1
                continue
            kept.append(DraftClaim(text, [eid], "llm", quote=quote))
        notes = [f"llm_dropped_unquoted_claims: {dropped}"] if dropped else []
        if not kept:
            return DraftAnswer("The documents do not contain a verifiable answer to this question.", [], json.dumps(data), notes)
        return DraftAnswer(" ".join(c.text for c in kept), kept, json.dumps(data), notes)
