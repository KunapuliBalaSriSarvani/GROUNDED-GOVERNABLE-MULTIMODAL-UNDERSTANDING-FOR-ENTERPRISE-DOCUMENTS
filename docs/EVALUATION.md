# Evaluation protocol

Run `python evaluation/run_evaluation.py`. It takes about a minute on a laptop and writes `evaluation/results/`:
- `summary.md`
- `all_rows.json`
- `benchmark_first_run.json` (frozen)
- `risk_coverage.png`
- `reliability.png`

CI runs the same script on every push and uploads the results.

## Question sets
| Set | Documents | Questions | How it was made |
| --- | --- | --- | --- |
| Fixture | Training policy PDF, operations dashboard PNG, meeting transcript, procedure video | 28 (24 answerable, 4 not) | Written together with the system; used as a regression set. |
| Held-out | Lab equipment booking policy (text) | 13 (10 + 3) | Never used to write or tune rules. |
| **Blind benchmark** | 4 new documents: travel and expense policy PDF, incident dashboard PNG, vendor contract (Markdown), onboarding video | **52 (39 + 13)** | Documents and questions were committed (commit `3e77dea`) **before the engine was ever run on them**. |

Unanswerable questions in the blind benchmark come in five types:
- **NT1**: absent topic
- **NT2**: absent attribute of a present entity
- **NT3**: a number or code that does not exist
- **NT4**: the answer is in a document outside the selected scope
- **NT5**: a near miss (the right metric for the wrong period)

## Metrics
- **Precision.** Correct answers divided by answered, over answerable questions. An answer is correct when the
  gold string appears in it, ignoring case and spaces.
- **Coverage.** Answered divided by answerable.
- **Unanswerable declined.** Abstentions on unanswerable questions.
- **Wrong answers released.** Wrong answers to answerable questions plus any answer to an unanswerable question.
- **ECE.** Expected calibration error, 10 bins, computed over released answers.
- **Risk-coverage curve and AURC.** Every question is a prediction and abstentions are never released. The
  release threshold is swept over confidence.
- **Latency.** p50 and p95 over 30 repetitions of every question, 2,790 timed queries in total.
- **Ablations:**
  - A1: no relevance check
  - A2: no out-of-scope check
  - A3: no claim verification (every cited draft is released)
  - A4: no business synonyms
- **Baseline B0.** The BM25 top-1 passage, always answered.

## Results
See `evaluation/results/summary.md` for the full tables. Main results:

| | Precision | Coverage | Unanswerable declined | Wrong released |
| --- | --- | --- | --- | --- |
| **Blind benchmark, first run (frozen, primary result)** | 87.1 % | 79.5 % | 11 / 13 | 6 |
| Blind benchmark after error analysis (v6.0.0) | 97.2 % | 92.3 % | 13 / 13 | 1 |
| All 93 questions, v6.0.0 | 98.5 % | 93.2 % | 20 / 20 | 1 |
| B0 BM25 top-1 | 74.0 % | 100 % | 0 / 20 | 39 |

Latency: p50 6.4 ms, p95 12.2 ms on the local engine. I5 in the fixture set asks for a figure the dashboard does not
show (pending staff per department), so its abstention is arguably correct; it is still counted as a miss.

### How to report the two benchmark numbers honestly
The **first-run** numbers are the unbiased estimate, because the benchmark was unseen. After that run, the failures
were analysed and fixed with **general rules only**, each with its own unit test on separate documents
(`backend/tests/test_v6_engine.py`):
- "4,500" is tokenised as one number;
- the stemmer removes doubled consonants ("submitted" becomes "submit");
- Markdown headings are context, not answers;
- an answer must add information beyond the question's own words;
- a numbered item or code named in the question must exist in the documents;
- table attributes must be columns of the table;
- "most X Y" picks column X.

No question-specific rule or synonym was added. The post-fix benchmark numbers are therefore **optimistic** and
must be labelled as such. A fresh blind set is needed for the next unbiased estimate.

## Remaining errors (v6.0.0)
These are paraphrases whose key words do not appear in the document:
- "mileage rate" (the document says "per kilometre");
- "file my expenses after I get back";
- "new employees collect";
- "required before activation", which needs step ordering.

The system **abstains** on all of them rather than guessing. One wrong answer remains: "payment terms" returned the
early-payment discount instead of the 45-day term. The optional semantic layer (dense retrieval + NLI) targets
paraphrase gaps; enable it and compare by running the script with `MMQA_SEMANTIC=auto` after
`scripts/fetch_models.py`.

## Calibration note
ECE is 0.22 because the system is **under-confident**: all 63 released answers with confidence 0.6 or higher
were correct, and the 0.5–0.6 bin was 80% correct. For a governance system, under-confidence is the safe direction. The risk-coverage curve, AURC 0.0004,
shows that confidence ranks answers well. Post-hoc calibration (isotonic or temperature) would need a larger
labelled set and is listed as future work.

## Limitations
- The documents are synthetic. Real enterprise corpora have noisier scans and longer documents.
- Audio is evaluated through its transcript in this environment. The speech path is exercised by the
  `test_end_to_end_acceptance` audio tests where faster-whisper models are available.
- Gold matching is string-based, so a correct paraphrased answer can count as wrong. All errors are listed
  per question in `summary.md` for manual review.

## Scale (v6.1)
`python evaluation/scale_test.py --sizes 50 200 500 1000` generates policy documents of about 30 sections each and
asks 60 questions whose answer sits in one specific document. Run on one CPU core of a laptop-class machine:

| Documents | Evidence units | Ingest per doc | First question (cold index) | Query p50 | Query p95 | Correct |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 1,397 | 5 ms | 173 ms | 20 ms | 30 ms | 57 / 60 |
| 200 | 5,674 | 6 ms | 396 ms | 65 ms | 92 ms | 58 / 60 |
| 500 | 14,155 | 6 ms | 1017 ms | 152 ms | 200 ms | 59 / 60 |
| 1000 | 28,246 | 8 ms | 1619 ms | 311 ms | 406 ms | 58 / 60 |

The first question after a restart builds the index; the server now does this in the background at start-up.
Latency still grows with the number of passages that share a question's words. Common words such as "policy"
match almost every passage. For workspaces far beyond about 2,000 documents, the planned upgrade is a
search engine with top-k pruning, such as OpenSearch or Postgres full-text search.
