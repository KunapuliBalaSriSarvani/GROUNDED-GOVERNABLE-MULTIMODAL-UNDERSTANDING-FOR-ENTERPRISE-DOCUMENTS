"""Tokenising, stemming and sentence helpers shared by retrieval, answering and verification."""
from __future__ import annotations
import re
from typing import Iterable, List

TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|[a-z0-9]+(?:\.[0-9]+)?%?")   # "4,500" is one number
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?%?")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "has", "have", "had", "will", "would",
    "can", "could", "should", "shall", "may", "might", "must", "it", "its", "this", "that", "these", "those", "there",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "many", "much", "me", "my", "we", "our",
    "you", "your", "i", "he", "she", "they", "them", "their", "his", "her", "any", "all", "some", "each", "per",
    "into", "than", "then", "so", "if", "not", "no", "yes", "also", "only", "just", "please", "kindly", "s",
    "often", "long", "far", "soon", "ever", "exactly", "actually", "after", "during", "done", "doing",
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
    "metric", "metrics", "figure", "figures", "kpi", "kpis",
}

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion", "percent",
}


def tokens(text: str) -> List[str]:
    return [t.replace(",", "") if t[0].isdigit() else t for t in TOKEN.findall(text.lower())]


def stem(w: str) -> str:
    """Light suffix stripper: employees/employee -> employe, required/require -> requir."""
    if w[0].isdigit():
        return w.rstrip("%")
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        w = w[:-1]
    if len(w) > 6 and w.endswith("tion"):
        w = w[:-3]                      # completion/complete -> complet, activation/activate -> activat
    if len(w) > 7 and w.endswith("ment"):
        w = w[:-4]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 4 and w[-1] == w[-2] and w[-1] in "bdgmnprt":
        w = w[:-1]                      # submitted -> submitt -> submit, planned -> plann -> plan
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
        if w in STOPWORDS or w in GENERIC or stem(w) in GENERIC_STEMS:
            continue
        s = stem(w)
        if s not in out:
            out.append(s)
    return out


def has_number(text: str) -> bool:
    return bool(NUMBER.search(text)) or any(w in NUMBER_WORDS for w in tokens(text))


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


# A full stop after a title, a common abbreviation or a single initial does not end a sentence:
# "Approved by Dr. A. Kumar" is one sentence.
_ABBREV = re.compile(r"(?:\b(?:dr|mr|mrs|ms|prof|sr|jr|st|no|nos|vs|etc|inc|ltd|co|corp|dept|fig|ref|approx|"
                     r"e\.g|i\.e|smt|shri|sri|er|rev|govt|pvt|mt|ave|est)|(?<![a-z])[a-z])\.$", re.I)


def _merge_abbrev(parts: List[str]) -> List[str]:
    out: List[str] = []
    for p in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def sentences(text: str) -> List[str]:
    """Split text into sentences and short lines; drops fragments under three words."""
    out: List[str] = []
    for block in re.split(r"\n\s*\n|\n", text):
        block = block.strip()
        if not block:
            continue
        for s in _merge_abbrev(_SENT_SPLIT.split(block)):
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


# Interchangeable business terms (a small, document-independent thesaurus). A question term counts as present when
# it, or a word from its group, occurs in the text. Groups are kept narrow: only words a reader would accept as the
# same thing in a policy, contract, report or meeting. Shown in the audit trail as "matched via".
CONCEPT_GROUPS = [
    "interval frequency every cycle periodicity recurrence",
    "deadline due expiry expire expiration lapse",
    "cost price fee charge",
    "approval approve authorisation authorization authorize authorise sign-off",
    "employee staff personnel worker headcount",
    "manager supervisor",
    "require requirement mandatory prerequisite necessary compulsory",
    "contact email phone telephone",
    "salary wage compensation remuneration",
    "leave vacation holiday",
    "revenue sales turnover income",
    "refund reimbursement reimburse",
    "penalty fine",
    "limit cap ceiling",
    "begin start commence",
    "pending outstanding remaining incomplete",
    "course training module programme program",
    "score mark grade",
    "meeting call session",
    "increase rise growth grew grow",
    "decrease decline drop fell reduction",
    "duration length",
    "customer client",
    "vendor supplier",
    "invoice bill",
    "purchase buy procure procurement",
    "delete remove erase",
    "error defect bug fault",
    "risk hazard threat",
]
EQUIV: dict = {}
for _g in CONCEPT_GROUPS:
    _stems = {stem(w) for w in _g.split()}
    for _s in _stems:
        EQUIV.setdefault(_s, set()).update(_stems)


# One-directional: a question about a length of time is answered by a passage stating hours, days, months ...
_TIME_UNITS = {stem(w) for w in "second minute hour day week month year".split()}
_MONEY = {stem(w) for w in "rupee rupees inr rs usd dollar eur euro gbp pound".split()}
for _w in "duration length interval frequency period time deadline due".split():
    EQUIV.setdefault(stem(_w), {stem(_w)}).update(_TIME_UNITS)
for _w in "price cost fee charge".split():
    EQUIV.setdefault(stem(_w), {stem(_w)}).update(_MONEY)

_FOCUS = re.compile(r"\b(?:what|which)(?:\s+is|\s+are|\s+was|\s+were|'s)\s+(?:the\s+|a\s+|an\s+)?"
                    r"((?:[a-z-]+\s+){0,2}?[a-z-]+)\s+(?:of|for|in|on|to|per|at)\b")
_COST_Q = re.compile(r"\bhow\s+much\b.*\b(cost|costs|charge|charged|pay|paid|fee)\b")


def focus_term(question: str):
    """The attribute a 'what is the X of Y' question asks for (X), stemmed; None when there is no such pattern."""
    q = question.lower()
    m = _FOCUS.search(q)
    if m:
        w = m.group(1).split()[-1]
        if w not in STOPWORDS and w not in GENERIC:
            return stem(w)
    m = _COST_Q.search(q)
    return stem(m.group(1)) if m else None


def equivalents(term: str) -> set:
    return EQUIV.get(term, {term}) | {term}


def term_in(term: str, have: set) -> bool:
    return term in have or bool(EQUIV.get(term, set()) & have)


def matched_share(terms: List[str], text_stems: List[str], weights: dict | None = None) -> float:
    """Weighted share of question terms found in the text. Exact matches first; a synonym match must use a word
    not already used by another term, so 'training' cannot stand for both 'training' and 'course'."""
    if not terms:
        return 0.0
    w = {t: (weights or {}).get(t, 1.0) for t in terms}
    have = set(text_stems)
    used, got = set(), 0.0
    for t in terms:
        if t in have:
            used.add(t)
            got += w[t]
    for t in terms:
        if t in have:
            continue
        free = (EQUIV.get(t, set()) & have) - used
        if free:
            used.add(sorted(free)[0])
            got += w[t]
    return got / sum(w.values())


GENERIC_STEMS = {stem(w) for w in GENERIC}


def novel_terms(question: str, text: str) -> set:
    """Content of the text that the question did not already contain. An answer that only repeats the question's
    words (a heading, a column title, a label without its value) tells the reader nothing."""
    q = set(stems(question))
    q |= {e for t in list(q) for e in EQUIV.get(t, ())}
    return {t for t in stems(text) if t not in q and t not in STOPWORDS and t not in GENERIC_STEMS and len(t) > 1}
