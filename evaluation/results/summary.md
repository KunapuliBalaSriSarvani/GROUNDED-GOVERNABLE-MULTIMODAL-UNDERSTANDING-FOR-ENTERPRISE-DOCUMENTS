# Evaluation results

Local extractive engine, no LLM. Latency over 30 runs per question (2790 timed queries): p50 6.4 ms, p95 12.2 ms.

## Main results

| Set | Questions | Answerable | Answered | Correct | Precision | Coverage | Unanswerable declined | Wrong answers released |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixture (regression) | 28 | 24 | 22 | 22 | 100.0 % | 91.7 % | 4 / 4 | 0 |
| Held-out policy | 13 | 10 | 10 | 10 | 100.0 % | 100.0 % | 3 / 3 | 0 |
| Blind benchmark | 52 | 39 | 36 | 35 | 97.2 % | 92.3 % | 13 / 13 | 1 |
| All | 93 | 73 | 68 | 67 | 98.5 % | 93.2 % | 20 / 20 | 1 |

Blind benchmark, first run (frozen): precision 87.1 %, coverage 79.5 %, unanswerable declined 11 / 13, wrong answers released 6.

## Calibration and selective answering

Expected calibration error (10 bins, released answers): **0.222**. Area under the risk-coverage curve: **0.0004** (lower is better). Charts: `risk_coverage.png`, `reliability.png`.

| Confidence bin | Answers | Mean confidence | Accuracy |
| --- | --- | --- | --- |
| 0.5-0.6 | 5 | 0.567 | 0.8 |
| 0.6-0.7 | 15 | 0.677 | 1.0 |
| 0.7-0.8 | 17 | 0.75 | 1.0 |
| 0.8-0.9 | 31 | 0.844 | 1.0 |

## By modality (all sets)

| Modality | Answerable | Precision | Coverage | Unanswerable declined |
| --- | --- | --- | --- | --- |
| audio (transcript) | 5 | 100.0 % | 100.0 % | 0 / 0 |
| image | 15 | 100.0 % | 93.3 % | 4 / 4 |
| mixed | 2 | 100.0 % | 100.0 % | 0 / 0 |
| pdf | 20 | 100.0 % | 90.0 % | 7 / 7 |
| text | 20 | 95.0 % | 100.0 % | 7 / 7 |
| video | 11 | 100.0 % | 81.8 % | 2 / 2 |

## Blind benchmark by question type

| Type | Questions | Correct |
| --- | --- | --- |
| NT1_absent_topic | 4 | 4 |
| NT2_absent_attribute | 3 | 3 |
| NT3_number_mismatch | 3 | 3 |
| NT4_out_of_scope_doc | 2 | 2 |
| NT5_near_miss | 1 | 1 |
| cross_scope | 2 | 2 |
| fact | 21 | 19 |
| kpi | 3 | 3 |
| page | 1 | 1 |
| paraphrase | 2 | 0 |
| region | 1 | 1 |
| step | 2 | 2 |
| superlative | 3 | 3 |
| table_cell | 4 | 4 |

## Ablation study (all sets)

| Variant | Precision | Coverage | Unanswerable declined | Wrong answers released | AURC |
| --- | --- | --- | --- | --- | --- |
| Full system | 98.5 % | 93.2 % | 20 / 20 | 1 | 0.0004 |
| A1 no relevance check | 97.1 % | 94.5 % | 20 / 20 | 2 | 0.0015 |
| A2 no out-of-scope check | 98.6 % | 94.5 % | 17 / 20 | 4 | 0.0044 |
| A3 no claim verification | 97.1 % | 94.5 % | 20 / 20 | 2 | 0.0289 |
| A4 no business synonyms | 98.4 % | 87.7 % | 20 / 20 | 1 | 0.0005 |
| B0 BM25 top-1, always answers | 74.0 % | 100.0 % | 0 / 20 | 39 | - |

## Questions not answered correctly

- I5 [fixture, fact] abstained_no_evidence: How many Support employees are pending? -> Insufficient evidence to answer reliably. The selected documents do not address this question.
- V3 [fixture, fact] abstained_no_evidence: What is required before activation? -> Insufficient evidence to answer reliably. No verifiable claims.
- B1-05 [benchmark, fact] abstained_no_evidence: What is the mileage rate for using a personal car? -> Insufficient evidence: the selected documents do not mention mileage, rate.
- B1-12 [benchmark, paraphrase] abstained_no_evidence: How long do I have to file my expenses after I get back? -> Insufficient evidence: the selected documents do not mention back.
- B3-10 [benchmark, paraphrase] answered: What are the payment terms? -> Early payment within 10 days earns a 2% discount. Kestrel Logistics buys packaging parts from Northwind Components.
- B4-01 [benchmark, fact] abstained_no_evidence: Where do new employees collect their laptop? -> Insufficient evidence: the selected documents do not mention new, employees.
