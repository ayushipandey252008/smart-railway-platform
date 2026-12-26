"""Detection and tracking scores. None means the metric was not measured."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..geometry import iou
from .discover import GroundTruthBox

PERSON = "person"


@dataclass
class Metric:
    value: float | None
    status: str
    reason: str = ""

    def as_dict(self) -> dict:
        return {"value": self.value, "status": self.status, "reason": self.reason}


def measured(value: float) -> Metric:
    return Metric(value=float(value), status="measured")


def unavailable(reason: str) -> Metric:
    return Metric(value=None, status="unavailable", reason=reason)


@dataclass
class DetectionScores:
    frames_evaluated: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: Metric = field(default_factory=lambda: unavailable("no annotated frames"))
    recall: Metric = field(default_factory=lambda: unavailable("no annotated frames"))
    mean_confidence: Metric = field(default_factory=lambda: unavailable("no annotated frames"))
    mean_tp_confidence: Metric = field(default_factory=lambda: unavailable("no annotated frames"))
    mean_fp_confidence: Metric = field(default_factory=lambda: unavailable("no annotated frames"))
    confidence_histogram: dict[str, list[int]] = field(
        default_factory=lambda: {"edges": [round(i / 10, 1) for i in range(11)], "tp": [0] * 10, "fp": [0] * 10}
    )
    tp_confidences: list[float] = field(default_factory=list)
    fp_confidences: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "frames_evaluated": self.frames_evaluated,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision.as_dict(),
            "recall": self.recall.as_dict(),
            "mean_confidence": self.mean_confidence.as_dict(),
            "mean_tp_confidence": self.mean_tp_confidence.as_dict(),
            "mean_fp_confidence": self.mean_fp_confidence.as_dict(),
            "confidence_histogram": self.confidence_histogram,
        }


@dataclass
class TrackingScores:
    frames_evaluated: int = 0
    id_switches: Metric = field(default_factory=lambda: unavailable("no tracking annotations"))
    id_consistency: Metric = field(default_factory=lambda: unavailable("no tracking annotations"))
    gt_identities: int = 0
    matches: int = 0

    def as_dict(self) -> dict:
        return {
            "frames_evaluated": self.frames_evaluated,
            "gt_identities": self.gt_identities,
            "matches": self.matches,
            "id_switches": self.id_switches.as_dict(),
            "id_consistency": self.id_consistency.as_dict(),
        }


@dataclass
class PredBox:
    bbox: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None
    class_name: str = PERSON


def detection_scores(
    frame_pairs: Sequence[tuple[list[PredBox], list[GroundTruthBox]]],
    *,
    iou_thresh: float = 0.5,
    class_name: str = PERSON,
    reason_if_empty: str = "no annotated frames",
) -> DetectionScores:
    scores = DetectionScores()
    if not frame_pairs:
        scores.precision = unavailable(reason_if_empty)
        scores.recall = unavailable(reason_if_empty)
        scores.mean_confidence = unavailable(reason_if_empty)
        scores.mean_tp_confidence = unavailable(reason_if_empty)
        scores.mean_fp_confidence = unavailable(reason_if_empty)
        return scores
    tp = fp = fn = 0
    tp_conf: list[float] = []
    fp_conf: list[float] = []
    for preds, gts in frame_pairs:
        pred_p = [box for box in preds if box.class_name.lower() == class_name]
        gt_p = [box for box in gts if box.class_name.lower() == class_name]
        matches, unmatched_p, unmatched_g = greedy_match(pred_p, gt_p, iou_thresh)
        tp += len(matches)
        fp += len(unmatched_p)
        fn += len(unmatched_g)
        for pi, _gi in matches:
            tp_conf.append(pred_p[pi].confidence)
        for pi in unmatched_p:
            fp_conf.append(pred_p[pi].confidence)
        scores.frames_evaluated += 1
    scores.true_positives = tp
    scores.false_positives = fp
    scores.false_negatives = fn
    scores.tp_confidences = tp_conf
    scores.fp_confidences = fp_conf
    scores.precision = measured(tp / (tp + fp)) if (tp + fp) else measured(0.0)
    scores.recall = measured(tp / (tp + fn)) if (tp + fn) else measured(0.0)
    all_conf = tp_conf + fp_conf
    scores.mean_confidence = measured(_mean(all_conf)) if all_conf else unavailable("no person predictions on annotated frames")
    scores.mean_tp_confidence = measured(_mean(tp_conf)) if tp_conf else unavailable("no true positives")
    scores.mean_fp_confidence = measured(_mean(fp_conf)) if fp_conf else unavailable("no false positives")
    scores.confidence_histogram = {
        "edges": [round(i / 10, 1) for i in range(11)],
        "tp": _histogram(tp_conf),
        "fp": _histogram(fp_conf),
    }
    return scores


def tracking_scores(
    frame_pairs: Sequence[tuple[list[PredBox], list[GroundTruthBox]]],
    *,
    iou_thresh: float = 0.5,
    reason_if_empty: str = "no tracking annotations",
) -> TrackingScores:
    scores = TrackingScores()
    if not frame_pairs:
        return scores
    last_id: dict[int, int] = {}
    switches = 0
    per_gt: dict[int, list[int]] = {}
    matches = 0
    for preds, gts in frame_pairs:
        gt_tracked = [box for box in gts if box.track_id is not None]
        pred_people = [box for box in preds if box.track_id is not None]
        if not gt_tracked:
            continue
        paired, _, _ = greedy_match(pred_people, gt_tracked, iou_thresh)
        scores.frames_evaluated += 1
        for pi, gi in paired:
            gt_id = int(gt_tracked[gi].track_id or 0)
            pred_id = int(pred_people[pi].track_id or 0)
            matches += 1
            per_gt.setdefault(gt_id, []).append(pred_id)
            previous = last_id.get(gt_id)
            if previous is not None and previous != pred_id:
                switches += 1
            last_id[gt_id] = pred_id
    scores.matches = matches
    scores.gt_identities = len(per_gt)
    if not per_gt:
        scores.id_switches = unavailable(reason_if_empty)
        scores.id_consistency = unavailable(reason_if_empty)
        return scores
    consistencies = []
    for pred_ids in per_gt.values():
        mode = max(set(pred_ids), key=pred_ids.count)
        consistencies.append(pred_ids.count(mode) / len(pred_ids))
    scores.id_switches = measured(float(switches))
    scores.id_consistency = measured(sum(consistencies) / len(consistencies))
    return scores


def greedy_match(
    preds: Sequence[PredBox],
    gts: Sequence[GroundTruthBox],
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    pairs: list[tuple[float, int, int]] = []
    for pi, pred in enumerate(preds):
        for gi, gt in enumerate(gts):
            score = iou(pred.bbox, gt.bbox)
            if score >= iou_thresh:
                pairs.append((score, pi, gi))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi))
    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    unmatched_g = [i for i in range(len(gts)) if i not in used_g]
    return matches, unmatched_p, unmatched_g


def combine_detection(parts: Iterable[DetectionScores], *, empty_reason: str) -> DetectionScores:
    items = list(parts)
    if not items:
        return detection_scores([], reason_if_empty=empty_reason)
    measured_parts = [item for item in items if item.precision.status == "measured"]
    if not measured_parts:
        return detection_scores([], reason_if_empty=empty_reason)
    pairs_tp = sum(item.true_positives for item in measured_parts)
    pairs_fp = sum(item.false_positives for item in measured_parts)
    pairs_fn = sum(item.false_negatives for item in measured_parts)
    synthetic = DetectionScores()
    synthetic.frames_evaluated = sum(item.frames_evaluated for item in measured_parts)
    synthetic.true_positives = pairs_tp
    synthetic.false_positives = pairs_fp
    synthetic.false_negatives = pairs_fn
    synthetic.precision = measured(pairs_tp / (pairs_tp + pairs_fp)) if (pairs_tp + pairs_fp) else measured(0.0)
    synthetic.recall = measured(pairs_tp / (pairs_tp + pairs_fn)) if (pairs_tp + pairs_fn) else measured(0.0)
    tp_conf = [value for item in measured_parts for value in item.tp_confidences]
    fp_conf = [value for item in measured_parts for value in item.fp_confidences]
    synthetic.tp_confidences = tp_conf
    synthetic.fp_confidences = fp_conf
    all_conf = tp_conf + fp_conf
    synthetic.mean_confidence = measured(_mean(all_conf)) if all_conf else unavailable("no person predictions on annotated frames")
    synthetic.mean_tp_confidence = measured(_mean(tp_conf)) if tp_conf else unavailable("no true positives")
    synthetic.mean_fp_confidence = measured(_mean(fp_conf)) if fp_conf else unavailable("no false positives")
    synthetic.confidence_histogram = {
        "edges": [round(i / 10, 1) for i in range(11)],
        "tp": _histogram(tp_conf),
        "fp": _histogram(fp_conf),
    }
    return synthetic


def combine_tracking(parts: Iterable[TrackingScores], *, empty_reason: str) -> TrackingScores:
    items = [item for item in parts if item.id_switches.status == "measured"]
    if not items:
        return tracking_scores([], reason_if_empty=empty_reason)
    total = TrackingScores()
    total.frames_evaluated = sum(item.frames_evaluated for item in items)
    total.gt_identities = sum(item.gt_identities for item in items)
    total.matches = sum(item.matches for item in items)
    total.id_switches = measured(sum(item.id_switches.value or 0.0 for item in items))
    weights = [max(1, item.gt_identities) for item in items]
    total.id_consistency = measured(
        sum((item.id_consistency.value or 0.0) * weight for item, weight in zip(items, weights)) / sum(weights)
    )
    return total


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _histogram(values: Sequence[float], bins: int = 10) -> list[int]:
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, max(0, int(value * bins)))
        counts[index] += 1
    return counts
