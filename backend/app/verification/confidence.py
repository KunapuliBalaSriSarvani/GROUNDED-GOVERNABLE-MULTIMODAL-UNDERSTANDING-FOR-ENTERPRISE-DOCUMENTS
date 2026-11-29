"""Five-state confidence gate."""
from dataclasses import dataclass
from app.schemas import AnswerStatus

HIGH, LOW = 0.55, 0.25


@dataclass
class GateDecision:
    status: AnswerStatus
    overall_confidence: float
    explanation: str


def decide(verdicts, ev_count):
    if ev_count == 0:
        return GateDecision(AnswerStatus.ABSTAINED_NO_EVIDENCE, 0.0, "No evidence retrieved.")
    if not verdicts:
        return GateDecision(AnswerStatus.ABSTAINED_NO_EVIDENCE, 0.0, "No verifiable claims.")
    relevant = [v for v in verdicts if v.entailment_label != "not_relevant"]
    if not relevant:
        return GateDecision(AnswerStatus.ABSTAINED_NO_EVIDENCE, 0.0,
                            "The selected documents do not address this question.")
    scores = [v.entailment_score for v in relevant]
    labels = [v.entailment_label for v in relevant]
    overall = sum(scores) / len(scores)
    ent = labels.count("entailed")
    ne = labels.count("not_entailed") + labels.count("no_citation")
    if ent > 0 and ne > 0 and len(relevant) > 1:
        return GateDecision(AnswerStatus.ABSTAINED_CONFLICTING, round(overall, 4), f"{ent} supported, {ne} not.")
    if overall < LOW:
        return GateDecision(AnswerStatus.ABSTAINED_LOW_CONFIDENCE, round(overall, 4), f"Avg {overall:.2f} below threshold.")
    if overall < HIGH:
        return GateDecision(AnswerStatus.ANSWERED_LOW_CONFIDENCE, round(overall, 4), f"Avg {overall:.2f} flagged.")
    return GateDecision(AnswerStatus.ANSWERED, round(overall, 4), f"Avg {overall:.2f} meets threshold.")
