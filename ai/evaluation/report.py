"""JSON and Markdown evaluation reports. Measured vs unavailable is explicit."""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import Metric
from .run import DatasetReport, VideoReport


def write_reports(output_dir: Path, report: DatasetReport) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    md_path = output_dir / "summary.md"
    json_path.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    for video in report.videos:
        video_dir = output_dir / video.video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        (video_dir / "report.json").write_text(json.dumps(video.as_dict(), indent=2) + "\n", encoding="utf-8")
        (video_dir / "report.md").write_text(render_video_markdown(video), encoding="utf-8")
    return json_path, md_path


def render_markdown(report: DatasetReport) -> str:
    lines = [
        "# Person-detection video evaluation",
        "",
        "YOLO and ByteTrack ran on every clip under `ai/datasets/person_detection/videos/`.",
        "This report **does not train** and does not write model weights.",
        "",
        f"- Weights (read-only): `{report.weights}`",
        f"- Output: `{report.output_dir}`",
        f"- Videos processed: {len(report.videos)}",
        "",
        "## Notes",
        "",
    ]
    for note in report.notes:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Aggregate metrics",
            "",
            "Only clips with real ground truth contribute. `unavailable` means the",
            "value was not measured — it is not zero.",
            "",
            _metrics_table(
                [
                    ("person precision (IoU 0.5)", report.detection.precision),
                    ("person recall (IoU 0.5)", report.detection.recall),
                    ("mean confidence (annotated frames)", report.detection.mean_confidence),
                    ("mean TP confidence", report.detection.mean_tp_confidence),
                    ("mean FP confidence", report.detection.mean_fp_confidence),
                    ("ID switches", report.tracking.id_switches),
                    ("ID consistency", report.tracking.id_consistency),
                ]
            ),
            "",
            _counts_block(report),
            "",
            "## Confidence histogram (true positives / false positives)",
            "",
            _histogram_block(report.detection.confidence_histogram),
            "",
            "## Per-video summary",
            "",
            "| video_id | synthetic | unlabelled | frames | detection | tracking | annotated video |",
            "|---|---|---|---:|---|---|---|",
        ]
    )
    for video in report.videos:
        lines.append(
            "| {id} | {syn} | {unl} | {frames} | {det} | {trk} | {vid} |".format(
                id=video.video_id,
                syn=_yes(video.synthetic),
                unl=_yes(video.unlabelled),
                frames=video.frames,
                det=_metric_cell(video.detection.precision, video.detection.recall),
                trk=_track_cell(video.tracking.id_switches, video.tracking.id_consistency),
                vid=video.annotated_video or "not written",
            )
        )
    lines.extend(["", "## Per-video details", ""])
    for video in report.videos:
        lines.append(render_video_markdown(video, heading_level=3))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_video_markdown(video: VideoReport, heading_level: int = 1) -> str:
    heading = "#" * heading_level
    lines = [
        f"{heading} `{video.video_id}`",
        "",
        f"- Path: `{video.path}`",
        f"- Synthetic: {_yes(video.synthetic)}",
        f"- Unlabelled: {_yes(video.unlabelled)}",
        f"- Frames processed: {video.frames}",
        f"- Weights: `{video.weights or 'injected detector'}`",
        f"- Annotated video: `{video.annotated_video or 'not written'}`",
        f"- Previews: {len(video.previews)}",
    ]
    if video.error:
        lines.append(f"- Error: {video.error}")
    if video.notes:
        lines.append("- Notes:")
        for note in video.notes:
            lines.append(f"  - {note}")
    lines.extend(
        [
            "",
            "### Detection (person, IoU 0.5, annotated frames only)",
            "",
            _metrics_table(
                [
                    ("precision", video.detection.precision),
                    ("recall", video.detection.recall),
                    ("mean confidence", video.detection.mean_confidence),
                    ("mean TP confidence", video.detection.mean_tp_confidence),
                    ("mean FP confidence", video.detection.mean_fp_confidence),
                ]
            ),
            "",
            f"TP={video.detection.true_positives} FP={video.detection.false_positives} "
            f"FN={video.detection.false_negatives} frames={video.detection.frames_evaluated}",
            "",
            "### Tracking",
            "",
            _metrics_table(
                [
                    ("ID switches", video.tracking.id_switches),
                    ("ID consistency", video.tracking.id_consistency),
                ]
            ),
            "",
            f"GT identities={video.tracking.gt_identities} matches={video.tracking.matches} "
            f"frames={video.tracking.frames_evaluated}",
            "",
        ]
    )
    if video.previews:
        lines.append("### Sample frames")
        lines.append("")
        for preview in video.previews:
            rel = Path(preview).name
            lines.append(f"- `{rel}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _metrics_table(rows: list[tuple[str, Metric]]) -> str:
    lines = [
        "| Metric | Status | Value | Reason |",
        "|---|---|---|---|",
    ]
    for name, metric in rows:
        value = "—" if metric.value is None else _fmt(metric.value)
        reason = metric.reason if metric.status == "unavailable" else ""
        lines.append(f"| {name} | **{metric.status}** | {value} | {reason} |")
    return "\n".join(lines)


def _counts_block(report: DatasetReport) -> str:
    det = report.detection
    trk = report.tracking
    return (
        f"Detection counts (labelled frames only): TP={det.true_positives} "
        f"FP={det.false_positives} FN={det.false_negatives} frames={det.frames_evaluated}.\n\n"
        f"Tracking counts: GT identities={trk.gt_identities} matches={trk.matches} "
        f"frames={trk.frames_evaluated}."
    )


def _histogram_block(histogram: dict) -> str:
    edges = histogram.get("edges") or []
    tp = histogram.get("tp") or []
    fp = histogram.get("fp") or []
    if not tp and not fp:
        return "_No confidence samples on annotated frames._"
    lines = [
        "| Confidence bin | TP | FP |",
        "|---|---:|---:|",
    ]
    for index, count in enumerate(tp):
        low = edges[index] if index < len(edges) else index / 10
        high = edges[index + 1] if index + 1 < len(edges) else 1.0
        fp_count = fp[index] if index < len(fp) else 0
        lines.append(f"| {low:.1f}–{high:.1f} | {count} | {fp_count} |")
    return "\n".join(lines)


def _metric_cell(precision: Metric, recall: Metric) -> str:
    if precision.status != "measured":
        return f"unavailable ({precision.reason})"
    return f"P={_fmt(precision.value)} R={_fmt(recall.value)}"


def _track_cell(switches: Metric, consistency: Metric) -> str:
    if switches.status != "measured":
        return f"unavailable ({switches.reason})"
    return f"switches={_fmt(switches.value, digits=0)} consistency={_fmt(consistency.value)}"


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    if digits == 0:
        return str(int(value))
    return f"{value:.{digits}f}"


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"
