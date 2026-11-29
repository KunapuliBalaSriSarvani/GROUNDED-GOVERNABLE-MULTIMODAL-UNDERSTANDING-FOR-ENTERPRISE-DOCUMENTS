"""In-memory search index, built once per document and reused by every question.

Before v6.1 every question re-read, re-tokenised and re-indexed every document in scope (1.5 s at 500 documents).
Now each document's tokens, term counts and postings are computed once, when it is first searched after
ingestion, and dropped when its evidence changes. A question then touches only the postings of its own terms.

Scores are identical to the previous per-query indexes:
  * BM25 reproduces rank_bm25.BM25Okapi (k1 1.5, b 0.75, epsilon 0.25, negative idf -> epsilon x mean idf);
  * TF-IDF reproduces sklearn TfidfVectorizer(stop_words="english", ngram_range=(1, 2)) with smooth idf and
    l2-normalised cosine similarity.
tests/test_v6_scale.py checks both against the reference libraries.
"""
from __future__ import annotations
import math, threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from app import storage
from app.schemas import EvidenceUnit

K1, B, EPS = 1.5, 0.75, 0.25
_analyzer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1).build_analyzer()
_lock = threading.RLock()


def _searchable(u: EvidenceUnit) -> bool:
    return u.source_type != "image_whole" and len(u.text.strip()) > 3


@dataclass
class DocIndex:
    document_id: str
    order: int                                   # position of the document's first evidence row (load order)
    units: List[EvidenceUnit]                    # every unit, in storage order
    search: List[int]                            # indexes of searchable units
    rtoks: List[List[str]]                       # retriever-stemmed tokens per searchable unit
    rtf: List[Counter]
    rpost: Dict[str, List[int]]                  # term -> searchable positions containing it
    ttf: List[Counter]                           # TF-IDF analyzer terms per searchable unit
    tpost: Dict[str, List[int]]
    vocab: set                                   # text_utils stems of all units (out-of-scope check)


def _build(did: str, order: int) -> DocIndex:
    from app.indexing.retriever import _stem, _tok
    from app.reasoning.text_utils import stems
    units = storage.load_evidence_for_docs([did])
    search = [i for i, u in enumerate(units) if _searchable(u)]
    rtoks, rtf, ttf = [], [], []
    rpost: Dict[str, List[int]] = {}
    tpost: Dict[str, List[int]] = {}
    for j, i in enumerate(search):
        toks = [_stem(w) for w in _tok(units[i].text)]
        c = Counter(toks)
        rtoks.append(toks)
        rtf.append(c)
        for t in c:
            rpost.setdefault(t, []).append(j)
        tc = Counter(_analyzer(units[i].text))
        ttf.append(tc)
        for t in tc:
            tpost.setdefault(t, []).append(j)
    vocab = {t for u in units for t in stems(u.text)}
    return DocIndex(did, order, units, search, rtoks, rtf, rpost, ttf, tpost, vocab)


@dataclass
class ScopeIndex:
    docs: List[DocIndex]
    units: List[EvidenceUnit] = field(default_factory=list)          # all units of the scope
    search_units: List[EvidenceUnit] = field(default_factory=list)   # searchable units, global positions
    rtoks: List[List[str]] = field(default_factory=list)
    rtf: List[Counter] = field(default_factory=list)
    ttf: List[Counter] = field(default_factory=list)
    offsets: List[int] = field(default_factory=list)
    vocab: set = field(default_factory=set)
    df_r: Counter = field(default_factory=Counter)
    df_t: Counter = field(default_factory=Counter)
    idf_r: Dict[str, float] = field(default_factory=dict)
    avgdl: float = 0.0
    _norms: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self):
        for d in self.docs:
            self.offsets.append(len(self.search_units))
            self.units += d.units
            self.search_units += [d.units[i] for i in d.search]
            self.rtoks += d.rtoks
            self.rtf += d.rtf
            self.ttf += d.ttf
            self.vocab |= d.vocab
            for t, p in d.rpost.items():
                self.df_r[t] += len(p)
            for t, p in d.tpost.items():
                self.df_t[t] += len(p)
        n = len(self.search_units)
        self.avgdl = sum(len(t) for t in self.rtoks) / n if n else 0.0
        neg, total = [], 0.0
        for t, f in self.df_r.items():
            v = math.log(n - f + 0.5) - math.log(f + 0.5)
            self.idf_r[t] = v
            total += v
            if v < 0:
                neg.append(t)
        eps = EPS * (total / len(self.idf_r)) if self.idf_r else 0.0
        for t in neg:
            self.idf_r[t] = eps

    def postings(self, term: str, kind: str) -> List[int]:
        out = []
        for off, d in zip(self.offsets, self.docs):
            p = (d.rpost if kind == "r" else d.tpost).get(term)
            if p:
                out += [off + j for j in p]
        return out

    def bm25(self, q_terms: List[str]) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        for q in q_terms:
            idf = self.idf_r.get(q) or 0
            for j in self.postings(q, "r"):
                f = self.rtf[j][q]
                dl = len(self.rtoks[j])
                scores[j] = scores.get(j, 0.0) + idf * (f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self.avgdl)))
        return scores

    def _idf_t(self, t: str) -> float:
        n = len(self.search_units)
        return math.log((1 + n) / (1 + self.df_t[t])) + 1

    def tfidf(self, query: str) -> Dict[int, float]:
        qc = Counter(t for t in _analyzer(query) if t in self.df_t)
        if not qc:
            return {}
        qv = {t: c * self._idf_t(t) for t, c in qc.items()}
        qn = math.sqrt(sum(v * v for v in qv.values()))
        dots: Dict[int, float] = {}
        for t, w in qv.items():
            for j in self.postings(t, "t"):
                dots[j] = dots.get(j, 0.0) + w * self.ttf[j][t] * self._idf_t(t)
        out = {}
        for j, dot in dots.items():
            nrm = self._norms.get(j)
            if nrm is None:
                nrm = math.sqrt(sum((c * self._idf_t(t)) ** 2 for t, c in self.ttf[j].items()))
                self._norms[j] = nrm
            if nrm and qn:
                out[j] = dot / (qn * nrm)
        return out


_docs: "OrderedDict[str, DocIndex]" = OrderedDict()
_scopes: "OrderedDict[Tuple[str, ...], ScopeIndex]" = OrderedDict()
MAX_DOCS, MAX_SCOPES = 5000, 8


def invalidate(document_id: Optional[str] = None):
    """Called by storage whenever a document's evidence is written or deleted."""
    with _lock:
        if document_id is None:
            _docs.clear()
        else:
            _docs.pop(document_id, None)
        _scopes.clear()


def doc_index(did: str, order: int = 0) -> DocIndex:
    with _lock:
        d = _docs.get(did)
        if d is None:
            d = _build(did, order)
            _docs[did] = d
            while len(_docs) > MAX_DOCS:
                _docs.popitem(last=False)
        else:
            _docs.move_to_end(did)
        return d


def scope_index(doc_ids: List[str]) -> ScopeIndex:
    key = tuple(sorted(set(doc_ids)))
    with _lock:
        s = _scopes.get(key)
        if s is not None:
            _scopes.move_to_end(key)
            return s
        order = storage.evidence_order(list(key))
        docs = sorted((doc_index(did, order.get(did, 0)) for did in key), key=lambda d: d.order)
        s = ScopeIndex(docs)
        _scopes[key] = s
        while len(_scopes) > MAX_SCOPES:
            _scopes.popitem(last=False)
        return s


storage.on_evidence_change(invalidate)
