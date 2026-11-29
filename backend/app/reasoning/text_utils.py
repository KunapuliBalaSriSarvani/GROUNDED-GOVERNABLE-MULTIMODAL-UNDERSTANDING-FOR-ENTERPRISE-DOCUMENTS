"""Tokenising, stemming and sentence helpers shared by retrieval, answering and verification."""
from __future__ import annotations
import re
from typing import Iterable, List

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "has", "have", "had", "will", "would",
    "can", "could", "should", "shall", "may", "might", "must", "it", "its", "this", "that", "these", "those", "there",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "many", "much", "me", "my", "we", "our",
    "you", "your", "i", "he", "she", "they", "them", "their", "his", "her", "any", "all", "some", "each", "per",
    "into", "than", "then", "so", "if", "not", "no", "yes", "also", "only", "just", "please", "kindly", "s",
    "often", "long", "far", "soon", "ever", "exactly", "actually",
}

# Words that name the document or the act of asking rather than the information wanted.
GENERIC = {
    "document", "documents", "doc", "file", "files", "page", "pages", "information", "info", "detail", "details",
    "show", "give", "tell", "list", "mention", "mentioned", "say", "says", "said", "state", "stated", "stating",
    "according", "uploaded", "upload", "provided", "given", "shown", "displayed", "display", "appear", "appears",
    "contain", "contains", "containing", "text", "content", "value", "video", "audio", "image", "picture",
    "photo", "pdf", "recording", "record", "dashboard", "slide", "poster", "wav", "mp3", "mp4", "png", "jpg", "jpeg",
    "need", "needs", "get", "find", "explain", "describe", "know", "want", "used", "use", "using", "section",
    "part", "number", "total", "amount", "happen", "happens", "instruction", "instructions", "mean", "means",
    "meaning", "maximum", "minimum", "max", "min", "regarding", "related", "relevant", "specific", "exact",
}

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion", "percent",
}


def tokens(text: str) -> List[str]:
    return TOKEN.findall(text.lower())


def stem(w: str) -> str:
    """Light suffix stripper: employees/employee -> employe, required/require -> requir."""
    if w[0].isdigit():
        return w.rstrip("%")
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        w = w[:-1]
    if len(w) > 7 and w.endswith("ment"):
        w = w[:-4]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    elif len(w) > 4 and w.endswith("y"):
        w = w[:-1]
    return w


def stems(text: str) -> List[str]:
    return [stem(w) for w in tokens(text)]


def content_terms(text: str) -> List[str]:
    """Stemmed terms that carry the information need (no stopwords, no generic words)."""
    out = []
    for w in tokens(text):
        if w in STOPWORDS or w in GENERIC:
            continue
        s = stem(w)
        if s not in out:
            out.append(s)
    return out


def has_number(text: str) -> bool:
    return bool(NUMBER.search(text)) or any(w in NUMBER_WORDS for w in tokens(text))


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentences(text: str) -> List[str]:
    """Split text into sentences and short lines; drops fragments under three words."""
    out: List[str] = []
    for block in re.split(r"\n\s*\n|\n", text):
        block = block.strip()
        if not block:
            continue
        for s in _SENT_SPLIT.split(block):
            s = s.strip(" \t-•")
            if len(s.split()) >= 2 or NUMBER.search(s):
                out.append(s)
    return out


def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def contains_fuzzy(haystack: str, needle: str, min_ratio: float = 0.9) -> bool:
    """True if needle appears in haystack, ignoring case/spacing/punctuation, or nearly so by token coverage."""
    h = " ".join(tokens(haystack))
    n = " ".join(tokens(needle))
    if not n:
        return False
    if n in h:
        return True
    nt = tokens(needle)
    hs = set(tokens(haystack))
    return sum(1 for t in nt if t in hs) / len(nt) >= min_ratio


def join_unique(parts: Iterable[str]) -> str:
    seen, out = set(), []
    for p in parts:
        k = p.lower()
        if k not in seen:
            seen.add(k)
            out.append(p)
    return " ".join(out)
