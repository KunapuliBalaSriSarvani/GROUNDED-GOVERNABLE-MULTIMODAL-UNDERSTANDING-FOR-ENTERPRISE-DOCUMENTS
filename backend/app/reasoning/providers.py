"""Reasoning providers. Choose with MMQA_PROVIDER = local | llm (default: llm when LLM_API_KEY is set, else local)."""
from __future__ import annotations
import logging, os
from app.reasoning.base import DraftAnswer, DraftClaim, ProviderConfigError, ReasoningProvider
from app.reasoning.extractive import EvidenceSynthesisProvider
from app.reasoning.llm import LLMProvider

logger = logging.getLogger(__name__)

__all__ = ["DraftAnswer", "DraftClaim", "ProviderConfigError", "ReasoningProvider",
           "EvidenceSynthesisProvider", "LLMProvider", "resolve_provider"]


def resolve_provider() -> ReasoningProvider:
    choice = os.environ.get("MMQA_PROVIDER", "").strip().lower()
    if choice != "local" and os.environ.get("LLM_API_KEY"):
        try:
            p = LLMProvider()
            logger.info("Reasoning provider: %s via %s", p.model, p.base_url)
            return p
        except Exception as e:
            logger.warning("LLM provider unavailable (%s); using local engine", e)
    return EvidenceSynthesisProvider()
