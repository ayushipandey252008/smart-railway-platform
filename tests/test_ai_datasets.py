from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ai.datasets.annotations import convert_to_yolo, validate_yolo_file
from ai.datasets.attribution import SourceRecord, write_manifest
from ai.datasets.catalog import TaskPaths, ensure_layout, get_task
from ai.datasets.duplicates import find_duplicates, leakage_groups
from ai.datasets.extract import extract_frames, sample_frame_indices, suggested_manifest_rows
from ai.datasets.media import validate_image
from ai.datasets.split import SplitError, collect_samples, plan_split, write_split
from ai.datasets.stats import collect_stats
from ai.datasets.validate import validate_dataset
from ai.datasets.visualize import write_report


def _png(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path, format="PNG")


def _task_tree(tmp_path: Path, name: str = "person_detection") -> TaskPaths:
    spec = get_task(name)
    root = tmp_path / "datasets"
    paths = TaskPaths.for_task(spec.name, root)
    ensure_layout(paths)
    paths.classes_file.write_text(_classes_yaml(name), encoding="utf-8")
    paths.sources.write_text("# sources\n", encoding="utf-8")
    return paths


def _classes_yaml(name: str) -> str:
    spec = get_task(name)
    lines = ["names:"]
    for index, label in enumerate(spec.classes):
        lines.append(f"  {index}: {label}")
    return "\n".join(lines) + "\n"


def _record(rel: str, video_id: str) -> SourceRecord:
    return SourceRecord(
        path=rel,
        video_id=video_id,
        source="Northern Railway CCTV (internal)",
        license="internal-non-redistributable",
        attribution="Indian Railways / RPF",
    )


def test_image_format_validation(tmp_path: Path):
    good = tmp_path / "ok.png"
    _png(good)
    assert validate_image(good) == []
    bad = tmp_path / "fake.jpg"
    bad.write_bytes(b"not an image")
    codes = {issue.code for issue in validate_image(bad)}
    assert "magic" in codes or "decode" in codes
    txt = tmp_path / "notes.txt"
    txt.write_text("x", encoding="utf-8")
    assert any(issue.code == "image_extension" for issue in validate_image(txt))


def test_yolo_annotation_validation(tmp_path: Path):
    spec = get_task("person_detection")
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    assert validate_yolo_file(label, spec) == []
    label.write_text("9 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    assert validate_yolo_file(label, spec)
    label.write_text("0 1.5 0.5 0.2 0.4\n", encoding="utf-8")
    assert validate_yolo_file(label, spec)


def test_coco_to_yolo_conversion(tmp_path: Path):
    coco = {
        "images": [{"id": 1, "file_name": "clipA_0001.jpg", "width": 100, "height": 50}],
        "categories": [{"id": 7, "name": "person"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 5, 20, 10]}],
    }
    source = tmp_path / "coco.json"
    source.write_text(json.dumps(coco), encoding="utf-8")
    out = tmp_path / "labels"
    written = convert_to_yolo(source, out, get_task("person_detection"), source_format="coco")
    text = written[0].read_text(encoding="utf-8").strip()
    class_id, xc, yc, w, h = text.split()
    assert class_id == "0"
    assert abs(float(xc) - 0.20) < 1e-6
    assert abs(float(yc) - 0.20) < 1e-6
    assert abs(float(w) - 0.20) < 1e-6
    assert abs(float(h) - 0.20) < 1e-6


def test_split_never_mixes_the_same_video(tmp_path: Path):
    paths = _task_tree(tmp_path)
    records = []
    for video, count in (("clipA", 4), ("clipB", 4), ("clipC", 4)):
        for index in range(count):
            rel = f"images/{video}_{index:04d}.png"
            _png(paths.root / rel, (index * 10, 40, 80))
            records.append(_record(rel, video))
    write_manifest(paths.manifest, records)
    plan = plan_split(collect_samples(paths), train=0.7, val=0.15, test=0.15, seed=1)
    train_ids = {sample.video_id for sample in plan.train}
    test_ids = {sample.video_id for sample in plan.test}
    val_ids = {sample.video_id for sample in plan.val}
    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(val_ids)
    assert test_ids.isdisjoint(val_ids)
    write_split(paths, plan)
    assignments = json.loads((paths.splits / "video_assignments.json").read_text(encoding="utf-8"))
    assert set(assignments) == {"clipA", "clipB", "clipC"}


def test_split_refuses_single_video_train_test(tmp_path: Path):
    paths = _task_tree(tmp_path)
    records = []
    for index in range(6):
        rel = f"images/onlyclip_{index:04d}.png"
        _png(paths.root / rel)
        records.append(_record(rel, "onlyclip"))
    write_manifest(paths.manifest, records)
    try:
        plan_split(collect_samples(paths), train=0.7, val=0.0, test=0.3, seed=0)
        raise AssertionError("expected SplitError")
    except SplitError:
        pass


def test_duplicate_and_cross_video_leakage(tmp_path: Path):
    paths = _task_tree(tmp_path)
    _png(paths.images / "clipA_0001.png", (12, 34, 56))
    _png(paths.images / "clipB_0001.png", (12, 34, 56))
    _png(paths.images / "clipB_0002.png", (200, 10, 10))
    write_manifest(
        paths.manifest,
        [
            _record("images/clipA_0001.png", "clipA"),
            _record("images/clipB_0001.png", "clipB"),
            _record("images/clipB_0002.png", "clipB"),
        ],
    )
    groups = find_duplicates(paths)
    leak = leakage_groups(groups)
    assert leak
    assert {"clipA", "clipB"} <= set(leak[0].video_ids)


def test_validate_requires_attribution(tmp_path: Path):
    paths = _task_tree(tmp_path)
    _png(paths.images / "clipA_0001.png")
    (paths.labels / "clipA_0001.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    report = validate_dataset("person_detection", root=tmp_path / "datasets")
    assert not report.ok
    assert any("manifest" in error for error in report.errors)
    write_manifest(paths.manifest, [_record("images/clipA_0001.png", "clipA")])
    report = validate_dataset("person_detection", root=tmp_path / "datasets")
    assert report.ok


def test_stats_and_visualization(tmp_path: Path):
    paths = _task_tree(tmp_path)
    _png(paths.images / "clipA_0001.png", (1, 2, 3))
    _png(paths.images / "clipB_0001.png", (4, 5, 6))
    (paths.labels / "clipA_0001.txt").write_text("0 0.4 0.4 0.2 0.3\n1 0.7 0.7 0.1 0.1\n", encoding="utf-8")
    (paths.labels / "clipB_0001.txt").write_text("0 0.3 0.3 0.2 0.2\n", encoding="utf-8")
    write_manifest(
        paths.manifest,
        [_record("images/clipA_0001.png", "clipA"), _record("images/clipB_0001.png", "clipB")],
    )
    spec = get_task("person_detection")
    stats = collect_stats(paths, spec)
    assert stats.images == 2
    assert stats.class_counts["person"] == 2
    assert stats.class_counts["backpack"] == 1
    report = write_report(paths, spec, stats)
    assert report.is_file()
    assert "person" in report.read_text(encoding="utf-8")


def test_crowd_and_anomaly_validation(tmp_path: Path):
    crowd = _task_tree(tmp_path, "crowd_density")
    _png(crowd.images / "clipA_0001.png")
    (crowd.labels / "clipA_0001.json").write_text(
        json.dumps({"count": 2, "points": [[0.1, 0.2], [0.3, 0.4]]}),
        encoding="utf-8",
    )
    write_manifest(crowd.manifest, [_record("images/clipA_0001.png", "clipA")])
    report = validate_dataset("crowd_density", root=tmp_path / "datasets")
    assert report.ok

    anomaly = _task_tree(tmp_path, "anomaly_detection")
    (anomaly.labels / "events.jsonl").write_text(
        json.dumps(
            {
                "video_id": "clipA",
                "start_s": 1.0,
                "end_s": 2.0,
                "label": "Person on Track",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = validate_dataset("anomaly_detection", root=tmp_path / "datasets")
    assert report.ok
    (anomaly.labels / "events.jsonl").write_text(
        json.dumps({"video_id": "clipA", "start_s": 3, "end_s": 1, "label": "Not A Class"}) + "\n",
        encoding="utf-8",
    )
    report = validate_dataset("anomaly_detection", root=tmp_path / "datasets")
    assert report.annotation_issues


def test_sample_frame_indices_every_and_fps():
    indices, stride = sample_frame_indices(100, every=10, start=1)
    assert stride == 10
    assert indices[0] == 1
    assert indices[1] == 11
    assert indices[-1] == 91
    indices, stride = sample_frame_indices(100, every=10, target_fps=2, source_fps=25)
    assert stride == 12
    assert indices == list(range(1, 101, 12))
    indices, stride = sample_frame_indices(50, every=5, max_frames=3, start=1)
    assert indices == [1, 6, 11]
    assert sample_frame_indices(0, every=10)[0] == []


def test_extract_frames_dry_run_writes_nothing(tmp_path: Path):
    paths = _task_tree(tmp_path)
    clip = paths.videos / "ndls_p3_clipA.mp4"
    clip.write_bytes(b"not a real mp4")
    write_manifest(paths.manifest, [_record("videos/ndls_p3_clipA.mp4", "ndls_p3_clipA")])
    try:
        results = extract_frames(paths, every=5, dry_run=True)
    except RuntimeError:
        # OpenCV missing: sampling still covered above; extraction cannot run.
        return
    assert results
    assert results[0].video_id == "ndls_p3_clipA"
    assert results[0].written or "unreadable" in " ".join(results[0].notes)
    assert list(paths.images.glob("*.jpg")) == []
    assert list(paths.labels.glob("*.txt")) == []


def test_extract_frames_samples_and_does_not_write_labels(tmp_path: Path):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return
    paths = _task_tree(tmp_path)
    video = paths.videos / "clipA.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    if not writer.isOpened():
        writer.release()
        return
    for index in range(20):
        frame = np.full((48, 64, 3), index, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    write_manifest(paths.manifest, [_record("videos/clipA.mp4", "clipA")])
    results = extract_frames(paths, every=5, start=1, force=True)
    assert results[0].sampled >= 1
    written = list(paths.images.glob("clipA_*.jpg"))
    assert written
    assert all(path.stat().st_size > 0 for path in written)
    assert list(paths.labels.glob("*.txt")) == []
    names = {path.name for path in written}
    assert "clipA_000001.jpg" in names
    rows = suggested_manifest_rows(paths, results)
    assert rows
    assert rows[0]["video_id"] == "clipA"
    assert rows[0]["license"] == "internal-non-redistributable"
    assert rows[0]["path"].startswith("images/")
