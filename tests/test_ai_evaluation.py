from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ai.config import AIConfig
from ai.datasets.attribution import SourceRecord, write_manifest
from ai.datasets.catalog import TaskPaths, ensure_layout
from ai.evaluation.cli import main as eval_main
from ai.evaluation.discover import GroundTruthBox, discover_videos, is_synthetic, yolo_center_to_xywh
from ai.evaluation.metrics import PredBox, detection_scores, tracking_scores
from ai.evaluation.run import PacketSource, evaluate_dataset
from ai.tracker import ScriptedDetector
from ai.types import FramePacket, ObjectDetection


def _record(rel: str, video_id: str, **kwargs) -> SourceRecord:
    values = dict(
        path=rel,
        video_id=video_id,
        source="Northern Railway CCTV (internal)",
        license="internal-non-redistributable",
        attribution="Indian Railways / RPF",
    )
    values.update(kwargs)
    return SourceRecord(**values)


def _layout(tmp_path: Path) -> TaskPaths:
    root = tmp_path / "datasets"
    paths = TaskPaths.for_task("person_detection", root)
    ensure_layout(paths)
    paths.classes_file.write_text("names:\n  0: person\n  1: backpack\n  2: handbag\n  3: suitcase\n", encoding="utf-8")
    (root / "tracking" / "labels").mkdir(parents=True, exist_ok=True)
    return paths


def _touch_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a real mp4")


def _packet(frame_index: int, camera_id: str = "clipA") -> FramePacket:
    image = Image.new("RGB", (64, 48), color=(20, 30, 40))
    return FramePacket(
        camera_id=camera_id,
        image=image,
        timestamp=frame_index / 10.0,
        frame_index=frame_index,
        width=64,
        height=48,
    )


def test_yolo_center_converts_to_top_left_before_iou():
    assert yolo_center_to_xywh(0.5, 0.5, 0.2, 0.4) == (0.4, 0.3, 0.2, 0.4)


def test_detection_precision_recall_and_confidence_bins():
    gt = [GroundTruthBox((0.10, 0.20, 0.20, 0.40), 0, "person")]
    hit = PredBox((0.11, 0.21, 0.20, 0.40), 0.91, class_name="person")
    miss = PredBox((0.70, 0.20, 0.15, 0.30), 0.40, class_name="person")
    scores = detection_scores([([hit, miss], gt)])
    assert scores.precision.status == "measured"
    assert scores.true_positives == 1
    assert scores.false_positives == 1
    assert scores.false_negatives == 0
    assert abs(scores.precision.value - 0.5) < 1e-9
    assert abs(scores.recall.value - 1.0) < 1e-9
    assert scores.confidence_histogram["tp"][9] == 1
    assert scores.confidence_histogram["fp"][4] == 1


def test_detection_metrics_unavailable_without_annotations():
    scores = detection_scores([], reason_if_empty="no person-detection annotations")
    assert scores.precision.status == "unavailable"
    assert scores.precision.value is None
    assert "no person-detection" in scores.precision.reason


def test_id_switch_and_consistency():
    gt = [
        GroundTruthBox((0.10, 0.20, 0.20, 0.40), 0, "person", track_id=7),
    ]
    frames = [
        ([PredBox((0.10, 0.20, 0.20, 0.40), 0.9, track_id=1)], gt),
        ([PredBox((0.11, 0.20, 0.20, 0.40), 0.9, track_id=1)], gt),
        ([PredBox((0.12, 0.20, 0.20, 0.40), 0.9, track_id=2)], gt),
    ]
    scores = tracking_scores(frames)
    assert scores.id_switches.status == "measured"
    assert scores.id_switches.value == 1
    assert abs(scores.id_consistency.value - (2 / 3)) < 1e-9


def test_tracking_unavailable_without_ids():
    scores = tracking_scores([], reason_if_empty="no tracking annotations")
    assert scores.id_switches.status == "unavailable"
    assert scores.id_consistency.value is None


def test_synthetic_and_unlabelled_never_expose_ground_truth(tmp_path: Path):
    paths = _layout(tmp_path)
    _touch_video(paths.videos / "sample_crossing.mp4")
    _touch_video(paths.videos / "ndls_p3_clipA.mp4")
    _touch_video(paths.videos / "unlabelled_yard.mp4")
    (paths.labels / "sample_crossing_000001.txt").write_text("0 0.50 0.50 0.20 0.40\n", encoding="utf-8")
    (paths.labels / "ndls_p3_clipA_000001.txt").write_text("0 0.50 0.50 0.20 0.40\n", encoding="utf-8")
    (paths.labels / "unlabelled_yard_000001.txt").write_text("0 0.50 0.50 0.20 0.40\n", encoding="utf-8")
    write_manifest(
        paths.manifest,
        [
            _record("videos/sample_crossing.mp4", "sample_crossing", notes="synthetic demo"),
            _record("videos/ndls_p3_clipA.mp4", "ndls_p3_clipA", notes="Written permission on file"),
            _record("videos/unlabelled_yard.mp4", "unlabelled_yard", notes="unlabelled footage"),
        ],
    )
    cases = {case.video_id: case for case in discover_videos(dataset_root=tmp_path / "datasets")}
    assert cases["sample_crossing"].synthetic
    assert not cases["sample_crossing"].has_detection_gt
    assert cases["unlabelled_yard"].unlabelled
    assert not cases["unlabelled_yard"].has_detection_gt
    assert cases["ndls_p3_clipA"].has_detection_gt
    assert is_synthetic(paths.videos / "sample_crossing.mp4", None, "sample_crossing")[0]


def test_evaluate_dataset_writes_reports_and_skips_synthetic_gt(tmp_path: Path):
    paths = _layout(tmp_path)
    _touch_video(paths.videos / "ndls_p3_clipA.mp4")
    _touch_video(paths.videos / "sample_crossing.mp4")
    (paths.labels / "ndls_p3_clipA_000001.txt").write_text("0 0.20 0.40 0.20 0.30 1\n", encoding="utf-8")
    (paths.labels / "ndls_p3_clipA_000002.txt").write_text("0 0.25 0.40 0.20 0.30 1\n", encoding="utf-8")
    (paths.labels / "sample_crossing_000001.txt").write_text("0 0.50 0.50 0.20 0.40 9\n", encoding="utf-8")
    mot = paths.root.parent / "tracking" / "labels" / "ndls_p3_clipA"
    mot.mkdir(parents=True, exist_ok=True)
    (mot / "seqinfo.ini").write_text("[Sequence]\nimWidth=64\nimHeight=48\n", encoding="utf-8")
    (mot / "gt.txt").write_text(
        "1,1,6.4,12.0,12.8,14.4,1,0,1\n2,1,9.6,12.0,12.8,14.4,1,0,1\n",
        encoding="utf-8",
    )
    write_manifest(
        paths.manifest,
        [
            _record("videos/ndls_p3_clipA.mp4", "ndls_p3_clipA"),
            _record("videos/sample_crossing.mp4", "sample_crossing", source="synthetic generator", notes="demo"),
        ],
    )
    box_a = (0.10, 0.25, 0.20, 0.30)
    box_b = (0.15, 0.25, 0.20, 0.30)
    detector = ScriptedDetector(
        [
            [ObjectDetection("person", 0.93, box_a, class_id=0)],
            [ObjectDetection("person", 0.88, box_b, class_id=0)],
        ]
    )
    frames = {
        "ndls_p3_clipA": PacketSource([_packet(1, "ndls_p3_clipA"), _packet(2, "ndls_p3_clipA")]),
        "sample_crossing": PacketSource([_packet(1, "sample_crossing")]),
    }

    def factory(case):
        return frames[case.video_id]

    out = tmp_path / "reports"
    report = evaluate_dataset(
        dataset_root=tmp_path / "datasets",
        output_dir=out,
        detector=detector,
        config=AIConfig(weights="unused.pt"),
        source_factory=factory,
        write_video=False,
        weights="unused.pt",
    )
    labelled = next(item for item in report.videos if item.video_id == "ndls_p3_clipA")
    synthetic = next(item for item in report.videos if item.video_id == "sample_crossing")
    assert labelled.detection.precision.status == "measured"
    assert labelled.detection.precision.value == 1.0
    assert labelled.detection.recall.value == 1.0
    assert labelled.tracking.id_switches.status == "measured"
    assert labelled.tracking.id_switches.value == 0
    assert labelled.tracking.id_consistency.value == 1.0
    assert synthetic.detection.precision.status == "unavailable"
    assert "synthetic" in synthetic.detection.precision.reason
    assert synthetic.tracking.id_switches.status == "unavailable"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["detection"]["precision"]["status"] == "measured"
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert "**measured**" in markdown
    assert "**unavailable**" in markdown
    assert "does not train" in markdown.lower() or "does not train" in "\n".join(report.notes).lower()
    assert (out / "ndls_p3_clipA" / "report.json").is_file()
    assert labelled.previews
    assert not list(out.rglob("*.pt"))


def test_unlabelled_clip_metrics_stay_unavailable(tmp_path: Path):
    paths = _layout(tmp_path)
    _touch_video(paths.videos / "yard.mp4")
    write_manifest(paths.manifest, [_record("videos/yard.mp4", "yard", notes="unlabelled")])
    detector = ScriptedDetector([[ObjectDetection("person", 0.9, (0.2, 0.2, 0.1, 0.2), class_id=0)]])

    def factory(_case):
        return PacketSource([_packet(1, "yard")])

    report = evaluate_dataset(
        dataset_root=tmp_path / "datasets",
        output_dir=tmp_path / "out",
        detector=detector,
        source_factory=factory,
        write_video=False,
        weights="yolov8n.pt",
    )
    video = report.videos[0]
    assert video.unlabelled
    assert video.detection.precision.status == "unavailable"
    assert video.tracking.id_switches.status == "unavailable"
    assert video.frames == 1


def test_cli_check_does_not_need_yolo(tmp_path: Path, capsys):
    paths = _layout(tmp_path)
    _touch_video(paths.videos / "clipA.mp4")
    write_manifest(paths.manifest, [_record("videos/clipA.mp4", "clipA")])
    code = eval_main(["--check", "--dataset-root", str(tmp_path / "datasets")])
    captured = capsys.readouterr()
    assert code == 0
    assert "clipA" in captured.out
    assert "does not load YOLO" in captured.out
