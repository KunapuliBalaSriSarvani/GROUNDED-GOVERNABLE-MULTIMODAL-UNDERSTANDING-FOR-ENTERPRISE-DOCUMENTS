"""Local grounded answering: every answer is a verbatim span (or a value computed from one) of the evidence.

No document-specific rules: the same code serves any organisation's files.
Strategies, chosen by the question's intent:
  qa / page_location -> best-matching sentence(s), ranked by IDF-weighted coverage of the question's key terms
  superlative        -> max/min over a parsed table column or over label-value lines
  region             -> text whose bounding box lies in the asked part of an image
  document_text      -> the document's full text in reading order
  summary            -> the most central sentences of the document, in reading order
"""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
from app.schemas import EvidenceUnit, Modality
from app.reasoning.base import DraftAnswer, DraftClaim, ReasoningProvider
from app.reasoning import intents as I
from app.reasoning.text_utils import GENERIC_STEMS, NUMBER, STOPWORDS, content_terms, focus_term, has_number, norm_space, matched_share, novel_terms, sentences, stem, stems, term_in, tokens

# Unit types that only describe a whole file; used when nothing finer exists for that document.
OVERVIEW_TYPES = {"image_full_ocr", "image_visual_description", "video_visual_summary", "audio_full_transcript"}
PLACEHOLDER_TYPES = {"image_whole", "video_keyframe"}
PREPOSITIONS = {"among", "across", "between", "within", "per", "than", "into", "over", "under", "by", "from", "of",
                "in", "on", "at", "for", "with", "during", "after", "before", "versus", "vs"}
TABLE_TYPES = {"pdf_table", "table", "text_table", "image_table", "docx_table", "xlsx_table", "pptx_table",
               "docx_picture_image_table", "pptx_picture_image_table"}
FINE_IMAGE_TYPES = {"image_metric_pair", "image_ocr_block", "image_key_value"}

MIN_COVERAGE = 0.5       # share of the question's key terms a passage must contain to be used
NUMERIC_Q = re.compile(r"\b(how (many|much|long|often|old|far)|what (number|percentage|percent|amount|score|rate|date|time|year)|when|"
                       r"number of|count of|total|rate|percentage|percent|price|cost|fee|budget|revenue|salary|age|"
                       r"minimum|maximum|duration|deadline|limit|at least|at most)\b", re.I)


@dataclass
class Passage:
    text: str
    ids: List[str]
    unit: EvidenceUnit
    kind: str = "sentence"   # sentence | frame | row
    context: str = ""        # section heading: used for matching and shown in page answers, not quoted

    @property
    def scored(self) -> str:
        return f"{self.context} {self.text}" if self.context else self.text


# ----------------------------------------------------------------------------- evidence preparation

def usable_units(units: Sequence[EvidenceUnit]) -> List[EvidenceUnit]:
    """Drop placeholders; keep whole-file overview units only for documents that have nothing finer."""
    units = [u for u in units if u.source_type not in PLACEHOLDER_TYPES and u.text.strip() and not u.text.startswith("[")]
    fine_docs = {u.document_id for u in units if u.source_type not in OVERVIEW_TYPES}
    return [u for u in units if u.source_type not in OVERVIEW_TYPES or u.document_id not in fine_docs]


def reading_order(units: Sequence[EvidenceUnit]) -> List[EvidenceUnit]:
    def key(iu):
        i, u = iu
        return (u.page_number or 0, u.timestamp_start_ms or 0, u.frame_number or 0,
                (u.bbox.y0 if u.bbox else 0), i)
    return [u for _, u in sorted(enumerate(units), key=key)]


def _digitless(s: str) -> str:
    return re.sub(r"\d+", "#", s.lower()).strip()


def passages(units: Sequence[EvidenceUnit]) -> List[Passage]:
    units = usable_units(units)
    out: List[Passage] = []

    # Audio: whisper segments cut sentences in half, so re-join each document's segments and re-split.
    audio = defaultdict(list)
    for u in units:
        if u.modality == Modality.AUDIO and u.source_type == "audio_segment":
            audio[u.document_id].append(u)
    for segs in audio.values():
        segs.sort(key=lambda u: u.timestamp_start_ms or 0)
        runs, cur = [], [segs[0]]
        for prev, u in zip(segs, segs[1:]):
            gap = (u.timestamp_start_ms or 0) - (prev.timestamp_end_ms or prev.timestamp_start_ms or 0)
            if gap > 1500:
                runs.append(cur)
                cur = []
            cur.append(u)
        runs.append(cur)
        for run in runs:
            text, spans = "", []
            for u in run:
                start = len(text) + (1 if text else 0)
                text = f"{text} {u.text.strip()}" if text else u.text.strip()
                spans.append((start, len(text), u))
            pos = 0
            for snt in sentences(text):
                i = text.find(snt, pos)
                if i < 0:
                    continue
                j = i + len(snt)
                pos = j
                cited = [u for a, b, u in spans if a < j and b > i]
                out.append(Passage(snt, [u.evidence_id for u in cited], cited[0]))

    for u in units:
        if u.modality == Modality.AUDIO and u.source_type == "audio_segment":
            continue
        if u.source_type == "video_frame_ocr":
            lines = [l.strip() for l in u.text.splitlines() if l.strip()]
            if lines:
                whole = lines[0] + (": " + " ".join(lines[1:]) if len(lines) > 1 else "")
                out.append(Passage(norm_space(whole), [u.evidence_id], u, "frame"))
            continue
        if "|" in u.text and u.source_type in TABLE_TYPES:
            lines = [l for l in u.text.splitlines() if "|" in l and not re.fullmatch(r"[\s|:-]+", l)]
            header = " / ".join(c.strip() for c in lines[0].strip().strip("|").split("|")) if lines else ""
            for line in lines[1:]:          # the header row is context for every row, not an answer
                out.append(Passage(norm_space(line), [u.evidence_id], u, "row", context=header))
            continue
        text, ctx = u.text, ""
        if re.match(r"^\s*#{1,6}\s", text):    # markdown: headings become context, never answers
            for block in re.split(r"(?m)^(?=\s*#{1,6}\s)", text):
                head, _, body = block.strip().partition("\n")
                if head.lstrip().startswith("#"):
                    hctx = head.lstrip("# ").strip()
                else:
                    hctx, body = "", block
                for s_ in sentences(body):
                    out.append(Passage(norm_space(s_), [u.evidence_id], u, context=hctx))
            continue
        # PDF blocks start with their section heading ("4. Refresher Training Refresher training is ..."):
        # the heading is matched as context but kept out of the quoted sentence.
        if u.section_path and text.startswith(u.section_path) and len(text) > len(u.section_path) + 20:
            text, ctx = text[len(u.section_path):].strip(), re.sub(r"^\d+[.)]\s*", "", u.section_path).strip()
        for s in sentences(text):
            out.append(Passage(norm_space(s), [u.evidence_id], u, context=ctx))

    seen, uniq = set(), []
    for p in out:
        k = p.text.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


# ----------------------------------------------------------------------------- scoring

def _idf(ps: Sequence[Passage]) -> Dict[str, float]:
    df = Counter()
    for p in ps:
        df.update(set(stems(p.scored)))
    n = max(len(ps), 1)
    return {t: math.log(1 + n / (1 + c)) for t, c in df.items()}


def coverage(terms: Sequence[str], text: str, idf: Dict[str, float]) -> float:
    if not terms:
        return 0.0
    return matched_share(list(terms), stems(text), {t: idf.get(t, math.log(2 + 1)) for t in terms})


def _score(q: str, terms: Sequence[str], p: Passage, idf: Dict[str, float]) -> float:
    cov = coverage(terms, p.scored, idf)
    if cov == 0:
        return 0.0
    s = cov + (0.1 * coverage(terms, p.text, idf) if p.context else 0.1 * cov)
    ql, pl = q.lower(), p.scored.lower()
    qt = [w for w in tokens(ql)]
    s += 0.08 * sum(1 for a, b in zip(qt, qt[1:]) if f"{a} {b}" in pl and a not in ("the", "of", "is"))
    numeric = bool(NUMERIC_Q.search(q))
    if numeric:
        s += 0.15 if has_number(p.text) else -0.3
    n = len(p.text.split())
    if n > 60:
        s -= 0.1
    if p.kind == "row":
        s -= 0.25
    return s


def rank(q: str, ps: Sequence[Passage], terms: Optional[Sequence[str]] = None) -> List[Tuple[float, float, Passage]]:
    terms = list(terms if terms is not None else content_terms(q))
    idf = _idf(ps)
    scored = [(_score(q, terms, p, idf), coverage(terms, p.scored, idf), p) for p in ps]
    return sorted([x for x in scored if x[0] > 0], key=lambda x: x[0], reverse=True)


# ----------------------------------------------------------------------------- tables & label-value lines

@dataclass
class Table:
    header: List[str]
    rows: List[List[str]]
    unit: EvidenceUnit


def parse_tables(units: Sequence[EvidenceUnit]) -> List[Table]:
    out = []
    for u in units:
        if "|" not in u.text:
            continue
        lines = [l for l in u.text.splitlines() if "|" in l and not re.fullmatch(r"[\s|:-]+", l)]
        if len(lines) < 2:
            continue
        cells = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
        width = len(cells[0])
        rows = [r for r in cells[1:] if len(r) == width]
        if rows:
            out.append(Table(cells[0], rows, u))
    return out


def _row_answers(q: str, p: "Passage") -> bool:
    """A table row answers only if every asked-for term names its label or one of the table's columns."""
    if p.kind != "row":
        return True
    have = set(stems(p.scored))
    return _attribute_named(q, content_terms(q), have)


def _attribute_named(q: str, ask: List[str], have: set) -> bool:
    """The attribute asked for ('the hotel LIMIT', 'how many ... are PENDING') must be a column; one other term
    may be the table's subject ('incidents'), which tables rarely repeat as a column."""
    if not ask:
        return True
    attr = focus_term(q) or ask[-1]
    if attr in ask and not term_in(attr, have):
        return False
    return sum(1 for x in ask if not term_in(x, have)) <= 1


def table_lookup(q: str, units: Sequence[EvidenceUnit]) -> Optional[DraftAnswer]:
    """'What is the completion rate of IT?' -> the cell in row 'IT', column 'Rate'. The row label must appear in the
    question (a label that is also a common word, like 'IT', must match its capitalisation) and at least one
    column header must share a key term with the question."""
    qterms = content_terms(q)          # ordered: the last term is usually the attribute asked for
    qtoks = set(tokens(q))
    raw = set(re.findall(r"[A-Za-z0-9&.-]+", q))
    best = None
    for t in parse_tables(units):
        for row in t.rows:
            label = row[0].strip()
            ltoks = tokens(label)
            if not ltoks or label.lower() in ("total", "(unreadable)"):
                continue
            # the whole label is in the question, or its first word is a distinctive code ("P2" in "P2 High")
            first = ltoks[0]
            if not (set(ltoks) <= qtoks or (first in qtoks and any(ch.isdigit() for ch in first) and len(first) >= 2)):
                continue
            if any(w in STOPWORDS for w in ltoks) and not set(label.split()) <= raw:
                continue
            ask = [x for x in qterms if x not in set(stems(label))]
            hdr = {k: set(stems(h)) for k, h in enumerate(t.header[1:], 1) if k < len(row)}
            cols = [k for k, hs in hdr.items() if any(term_in(x, hs) for x in ask)]
            # every asked-for term must name a column (or the label column), else the table does not answer
            named = list(hdr.values()) + [set(stems(t.header[0]))]
            if not cols or not _attribute_named(q, ask, set().union(*named)):
                continue
            score = len(ltoks) * 2 + len(cols)
            if not best or score > best[0]:
                best = (score, t, row, cols)
    if not best:
        return None
    _, t, row, cols = best
    cells = "; ".join(f"{t.header[k]} = {row[k]}" for k in cols)
    quote = " | ".join(row)
    text = f"{row[0]}: {cells} (table row: {quote})."
    return DraftAnswer(text, [DraftClaim(text, [t.unit.evidence_id], "table", quote=quote)], "[table]")


def _num(s: str) -> Optional[float]:
    m = NUMBER.search(s)
    if not m:
        return None
    try:
        return float(m.group().replace(",", "").rstrip("%"))
    except ValueError:
        return None


SUPERLATIVE_WORDS = {"highest", "lowest", "maximum", "minimum", "max", "min", "largest", "smallest", "greatest",
                     "least", "most", "fewest", "best", "worst", "top", "bottom"}
_DATEISH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b|\b(period|date|year|effective|fy)\b", re.I)


def _looks_like_year(num: str, line: str) -> bool:
    return num.isdigit() and 1900 <= int(num) <= 2100 and bool(_DATEISH.search(line))


def _wants_percent(q: str) -> bool:
    return bool(re.search(r"\b(rate|percent|percentage|ratio|share)\b|%", q, re.I))


def superlative(q: str, units: Sequence[EvidenceUnit], direction: str) -> Optional[DraftAnswer]:
    pick = max if direction == "max" else min
    word = "highest" if direction == "max" else "lowest"
    qterms = set(content_terms(q))

    # 1. A table column named in the question: the header matching the first question term after the superlative word.
    qtok = tokens(q)
    sup_at = next((i for i, w in enumerate(qtok) if w in SUPERLATIVE_WORDS), 0)
    order = [stems(w)[0] for w in qtok[sup_at + 1:] if stems(w)] + [stems(w)[0] for w in qtok[:sup_at] if stems(w)]
    phrase = []
    for w in qtok[sup_at + 1:]:
        if w in STOPWORDS or w in PREPOSITIONS:   # the noun phrase ends at "of", "among", "across", ...
            break
        phrase.append(stems(w)[0])
    phrase = [x for x in phrase if x not in GENERIC_STEMS]
    # "highest completion RATE": the head noun names the column; "most PENDING employees": with a count
    # quantifier (most, fewest, least) the first word does.
    count_q = qtok[sup_at] in ("most", "fewest", "least", "more", "fewer") if qtok else False
    head = (phrase[0] if count_q else phrase[-1]) if phrase else None
    for t in parse_tables(units):
        matches = [(0 if head and head in stems(h) else 1, order.index(next(x for x in stems(h) if x in order)), ci, h)
                   for ci, h in enumerate(t.header[1:], start=1) if set(stems(h)) & set(order)]
        for _, _, ci, h in sorted(matches):
            rows = [r for r in t.rows if r[0].strip().lower() not in ("total", "overall", "sum", "grand total")]
            vals = [(v, r) for r in rows if (v := _num(r[ci])) is not None]
            if len(vals) < 2:
                continue
            best = pick(v for v, _ in vals)
            top = [r for v, r in vals if v == best]
            names = " and ".join(r[0] for r in top)
            verb = "have" if len(top) > 1 else "has"
            rows_text = " ; ".join(", ".join(f"{t.header[k]} {r[k]}" for k in range(1, min(len(r), len(t.header)))) for r in top)
            ans = f"{names} {verb} the {word} {h} ({top[0][ci]}). Row{'s' if len(top) > 1 else ''}: {rows_text}."
            claims = [DraftClaim(f"{r[0]} {h} {r[ci]}", [t.unit.evidence_id], "superlative", quote=" | ".join(r)) for r in top]
            return DraftAnswer(ans, claims, "[table_superlative]")

    # 2. Label-value lines (dashboards, OCR rows, key-value text).
    pct = _wants_percent(q)
    cands = []
    for u in usable_units(units):
        for line in u.text.splitlines():
            line = norm_space(line)
            nums = [m.group() for m in NUMBER.finditer(line)]
            if pct:
                nums = [n for n in nums if n.endswith("%")]
            if not nums:
                continue
            first = line.find(nums[0])
            label_words = re.findall(r"[A-Za-z][A-Za-z&/\-]*", line[:first])
            label = " ".join(label_words[-3:]).strip(" :")
            target = nums[-1] if pct else nums[0]
            v = _num(target)
            if v is not None and _looks_like_year(target, line):
                continue
            if v is not None:
                pref = 1 if u.source_type == "image_metric_pair" else 0
                cands.append((v, pref, label, target, line, u))
    if head and head not in GENERIC_STEMS:
        # "highest BUDGET": a number qualifies only if its own line names what was asked
        cands = [c for c in cands if term_in(head, set(stems(c[4])))]
    if len(cands) >= 2:
        if not pct and any(c[1] for c in cands):
            cands = [c for c in cands if c[1]]
        v, _, label, target, line, u = pick(cands, key=lambda c: c[0])
        who = f"{label} " if label else ""
        ans = f"The {word} value is {target} ({who}— \"{line}\")."
        return DraftAnswer(ans, [DraftClaim(f"{who}{target}".strip(), [u.evidence_id], "superlative", quote=line)], "[line_superlative]")
    return None


# ----------------------------------------------------------------------------- image regions

def region(q: str, units: Sequence[EvidenceUnit], where: str, filenames: Dict[str, str]) -> Optional[DraftAnswer]:
    v, h = where.split("-")
    by_doc = defaultdict(list)
    for u in units:
        if u.modality == Modality.IMAGE and u.bbox is not None:
            by_doc[u.document_id].append(u)
    claims, parts = [], []
    for did, us in by_doc.items():
        W = max(u.bbox.x1 for u in us) or 1
        H = max(u.bbox.y1 for u in us) or 1
        fine = [u for u in us if u.source_type in FINE_IMAGE_TYPES]
        pairs = [u for u in fine if u.source_type == "image_metric_pair"]
        pool = pairs or fine
        hits = []
        for u in pool:
            cx, cy = (u.bbox.x0 + u.bbox.x1) / 2 / W, (u.bbox.y0 + u.bbox.y1) / 2 / H
            okv = cy < 0.5 if v == "top" else cy >= 0.5 if v == "bottom" else 1 / 3 <= cy <= 2 / 3
            okh = cx >= 0.5 if h == "right" else cx < 0.5 if h == "left" else 1 / 3 <= cx <= 2 / 3
            if okv and okh:
                hits.append(u)
        if re.search(r"\b(value|number|figure|amount|metric)\b", q, re.I):
            hits = [u for u in hits if has_number(u.text)] or hits
        for u in sorted(hits, key=lambda u: (u.bbox.y0, u.bbox.x0))[:4]:
            claims.append(DraftClaim(norm_space(u.text), [u.evidence_id], "region", quote=norm_space(u.text)))
            parts.append(norm_space(u.text))
        if hits:
            name = filenames.get(did, "the image")
            return DraftAnswer(f"In the {where.replace('-', ' ')} of {name}: " + "; ".join(parts) + ".", claims, "[region]")
    return None


# ----------------------------------------------------------------------------- whole-document answers

def document_text(units: Sequence[EvidenceUnit], filename: str, max_chars: int = 20000) -> DraftAnswer:
    us = reading_order(usable_units(units))
    if any(u.source_type == "video_frame_ocr" for u in us):
        us = [u for u in us if u.source_type != "video_visual_summary"]
    chunks, claims, cur, cur_ids = [], [], [], []
    total = 0
    for u in us:
        t = norm_space(u.text)
        if total + len(t) > max_chars:
            break
        total += len(t) + 1
        cur.append(t)
        cur_ids.append(u.evidence_id)
        if sum(len(x) for x in cur) > 600:
            chunks.append(" ".join(cur))
            claims.append(DraftClaim(" ".join(cur), list(cur_ids), "document", quote=" ".join(cur)))
            cur, cur_ids = [], []
    if cur:
        chunks.append(" ".join(cur))
        claims.append(DraftClaim(" ".join(cur), list(cur_ids), "document", quote=" ".join(cur)))
    sep = "\n\n"
    body = sep.join(chunks)
    note = "" if total <= max_chars else f"{sep}[Text truncated at {max_chars:,} characters.]"
    return DraftAnswer(f"Full text of {filename}:{sep}{body}{note}", claims, "[document_text]")


def summary(units: Sequence[EvidenceUnit], filename: str, k: int = 5) -> DraftAnswer:
    ps = [p for p in passages(units) if p.kind != "row" and len(p.text.split()) >= 5]
    if not ps:
        return document_text(units, filename, 3000)
    order = {id(p): i for i, p in enumerate(ps)}
    idf = _idf(ps)
    centroid = Counter()
    for p in ps:
        centroid.update(set(stems(p.text)))
    def central(p):
        st = set(stems(p.text))
        return sum(idf.get(t, 0) * centroid[t] for t in st) / (1 + len(st)) ** 0.5
    top = sorted(ps, key=central, reverse=True)[: min(k, max(2, len(ps) // 3))]
    top.sort(key=lambda p: order[id(p)])
    claims = [DraftClaim(p.text, p.ids, "document", quote=p.text) for p in top]
    return DraftAnswer(f"Summary of {filename} (key sentences, quoted): " + " ".join(p.text for p in top), claims, "[summary]")


# ----------------------------------------------------------------------------- provider

class EvidenceSynthesisProvider(ReasoningProvider):
    """Local, deterministic, document-agnostic grounded answering (no API key needed)."""
    name = "evidence_synthesis"

    def draft_answer(self, query: str, evidence: List[EvidenceUnit], intent: Optional[I.Intent] = None,
                     filenames: Optional[Dict[str, str]] = None) -> DraftAnswer:
        intent = intent or I.classify(query)
        filenames = filenames or {}
        if not evidence:
            return DraftAnswer("No evidence available.", [], "[abstain]")
        if intent.kind == I.SUPERLATIVE:
            got = superlative(query, evidence, intent.direction or "max")
            if got:
                return got
        if intent.kind == I.REGION:
            got = region(query, evidence, intent.region or "top-right", filenames)
            if got:
                return got
            return DraftAnswer("No text was found in that part of the selected images.", [], "[abstain]")
        if intent.kind == I.QA:
            got = table_lookup(query, evidence)
            if got:
                return got
        return self._sentences(query, evidence, page_mode=intent.kind == I.PAGE_LOCATION)

    def _sentences(self, q: str, evidence: Sequence[EvidenceUnit], page_mode: bool = False) -> DraftAnswer:
        ps = passages(evidence)
        ranked = rank(q, ps)
        need = MIN_COVERAGE if len(content_terms(q)) <= 3 else MIN_COVERAGE - 0.1
        if not ranked or ranked[0][1] < need:
            return DraftAnswer("The selected documents do not contain a passage that answers this question.", [], "[abstain]")
        # "step 4", "page 2", "section 3": the numbered item named in the question must appear verbatim.
        phrases = [f"{a} {b}" for a, b in re.findall(r"\b([a-z]{3,})\s+(\d+[a-z]?)\b", q.lower()) if a not in STOPWORDS and a not in ("than", "the", "and", "within", "over", "under", "least", "most", "every")]
        if phrases:
            exact = [x for x in ranked if all(ph in x[2].scored.lower() for ph in phrases)]
            if not exact:   # "tier 4", "day 5": the numbered item the question names is not in the documents
                return DraftAnswer(f"The selected documents do not mention {' / '.join(phrases)}.", [], "[abstain]")
            ranked = exact
        ranked = [x for x in ranked if novel_terms(q, x[2].text) and _row_answers(q, x[2])]
        if not ranked:
            return DraftAnswer("The matching passages only repeat the question's words.", [], "[abstain]")
        best_s, best_c, best = ranked[0]
        numeric = bool(NUMERIC_Q.search(q))
        if numeric and not has_number(best.text):
            with_num = [x for x in ranked if has_number(x[2].text)]
            if with_num and with_num[0][1] >= need:
                best_s, best_c, best = with_num[0]
        chosen = [best]
        terms = content_terms(q)
        q_nums = {t for t in terms if t[0].isdigit()}
        best_stems = set(stems(best.scored))
        missing = [t for t in terms if t not in best_stems]
        # a missing term that only modifies a covered one ("project" in "project guide") names no separate
        # thing to look for, so it does not justify appending a second passage
        q_words = [stem(w) for w in re.findall(r"[a-z0-9]+", q.lower())]
        modifiers = {a for a, b in zip(q_words, q_words[1:]) if b in best_stems and b in terms}
        for s_, c, p in ranked[1:6]:
            if len(chosen) >= 2:
                break
            ps_ = set(stems(p.scored))
            if q_nums - ps_ or (numeric and not has_number(p.text)):
                continue
            if p.text.lower() in best.text.lower() or best.text.lower() in p.text.lower():
                continue
            if any(ph not in p.text.lower() for ph in phrases):
                continue
            if any(t in ps_ and t not in modifiers for t in missing) and c >= MIN_COVERAGE * 0.6:
                chosen.append(p)
        claims = []
        parts = []
        for p in chosen:
            text = p.text
            if page_mode and p.unit.page_number is not None:
                where = f" ({p.context})" if p.context else ""
                text = f"Page {p.unit.page_number}{where}: {p.text}"
            parts.append(text)
            claims.append(DraftClaim(text, p.ids, "extractive", quote=p.scored))
        return DraftAnswer(" ".join(parts), claims, "[extractive]")

    def document_answer(self, intent: I.Intent, units: Sequence[EvidenceUnit], filename: str) -> DraftAnswer:
        if intent.kind == I.SUMMARY:
            return summary(units, filename)
        return document_text(units, filename)
