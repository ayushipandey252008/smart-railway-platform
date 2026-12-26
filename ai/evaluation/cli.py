"""CLI for real-world YOLO + ByteTrack video evaluation.

    python -m ai.evaluation --check
    python -m ai.evaluation --device cpu
    python -m ai.evaluation --weights ai/models/person_detection/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import AIConfig
from ..tracker import resolve_person_weights
from .discover import discover_videos
from .run import evaluate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the existing YOLO person detector on videos in "
            "ai/datasets/person_detection/. Inference only — no training."
        )
    )
    parser.add_argument("--check", action="store_true", help="List videos and GT availability; do not run YOLO")
    parser.add_argument("--weights", default="", help="Existing checkpoint (default: trained best.pt or yolov8n.pt)")
    parser.add_argument("--device", default="", help="cpu | 0 | mps | cuda:0 (passed to Ultralytics)")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Parent of person_detection/ (default: ai/datasets)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Report directory (default: person_detection/reports/video_eval)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop each clip after N frames (0 = all)")
    parser.add_argument("--preview-every", type=int, default=10, help="Save a JPEG every N frames")
    parser.add_argument("--no-video", action="store_true", help="Skip annotated MP4 writers")
    args = parser.parse_args(argv)

    cases = discover_videos(dataset_root=args.dataset_root)
    if args.check:
        return _print_check(cases)

    weights = args.weights or resolve_person_weights()
    config = AIConfig(weights=weights, device=args.device)
    report = evaluate_dataset(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        config=config,
        max_frames=args.max_frames,
        preview_every=args.preview_every,
        write_video=not args.no_video,
        weights=weights,
    )
    print(f"weights={report.weights} (read-only, not modified)")
    print(f"output={report.output_dir}")
    print(f"videos={len(report.videos)}")
    print(
        json.dumps(
            {
                "precision": report.detection.precision.as_dict(),
                "recall": report.detection.recall.as_dict(),
                "id_switches": report.tracking.id_switches.as_dict(),
                "id_consistency": report.tracking.id_consistency.as_dict(),
            },
            indent=2,
        )
    )
    errors = [item.video_id for item in report.videos if item.error]
    if errors:
        print(f"videos with errors: {', '.join(errors)}", file=sys.stderr)
        return 1
    return 0


def _print_check(cases) -> int:
    if not cases:
        print("No videos in ai/datasets/person_detection/videos/. Nothing to evaluate.")
        print("Synthetic or unlabelled clips, if added later, will never be used as ground truth.")
        return 0
    print(f"Found {len(cases)} video(s). --check does not load YOLO or change weights.")
    print("video_id\tsynthetic\tunlabelled\tdetection_gt_frames\ttracking_gt_frames\tpath")
    for case in cases:
        print(
            f"{case.video_id}\t{str(case.synthetic).lower()}\t{str(case.unlabelled).lower()}\t"
            f"{len(case.detection_gt)}\t{len(case.tracking_gt)}\t{case.path}"
        )
        if case.gt_blocked_reason:
            print(f"  ground truth blocked: {case.gt_blocked_reason}")
    return 0
