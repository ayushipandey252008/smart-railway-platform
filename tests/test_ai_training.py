from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from ai.datasets.attribution import SourceRecord, write_manifest
from ai.datasets.catalog import TaskPaths, ensure_layout, get_task
from ai.datasets.split import collect_samples, plan_split, write_split
from ai.training.config import TrainConfig, resolve_device
from ai.training.data_yaml import write_person_detection_yaml
from ai.training.person_yolo import train_person_detector
from ai.training.readiness import DatasetNotReady, inspect_person_detection, require_ready


def _png(path: Path, color: tuple[int, int, int] = (10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="PNG")


def _record(rel: str, video_id: str) -> SourceRecord:
    return SourceRecord(
        path=rel,
        video_id=video_id,
        source="Northern Railway CCTV (internal)",
        license="internal-non-redistributable",
        attribution="Indian Railways / RPF",
    )


def _ready_dataset(tmp_path: Path) -> TaskPaths:
    spec = get_task("person_detection")
    paths = TaskPaths.for_task(spec.name, tmp_path / "datasets")
    ensure_layout(paths)
    paths.classes_file.write_text(
        "names:\n  0: person\n  1: backpack\n  2: handbag\n  3: suitcase\n",
        encoding="utf-8",
    )
    paths.sources.write_text("# sources\n", encoding="utf-8")
    records = []
    for video in ("clipA", "clipB", "clipC"):
        for index in range(2):
            rel = f"images/{video}_{index:04d}.png"
            image_path = paths.root / rel
            image_path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(f"{video}:{index}".encode()).digest()
            image = Image.new("RGB", (64, 64))
            pixels = []
            for i in range(64 * 64):
                b = digest[i % 32]
                pixels.append(((b + i) % 256, (b * 3 + index * 13) % 256, (ord(video[-1]) * 9 + i) % 256))
            image.putdata(pixels)
            image.save(image_path, format="PNG")
            (paths.labels / f"{video}_{index:04d}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
            records.append(_record(rel, video))
    write_manifest(paths.manifest, records)
    write_split(paths, plan_split(collect_samples(paths), train=0.34, val=0.33, test=0.33, seed=1))
    return paths


class _FakeMatrix:
    def __init__(self, data: list[list[float]]) -> None:
        self.matrix = data


class FakeYOLO:
    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.names = {0: "person", 1: "backpack", 2: "handbag", 3: "suitcase"}
        self.train_calls: list[dict] = []
        self.val_calls: list[dict] = []

    def train(self, **kwargs):
        self.train_calls.append(kwargs)
        run = Path(kwargs["project"]) / kwargs["name"]
        (run / "weights").mkdir(parents=True, exist_ok=True)
        (run / "weights" / "best.pt").write_bytes(b"best-checkpoint")
        (run / "weights" / "last.pt").write_bytes(b"last-checkpoint")
        (run / "results.csv").write_text("epoch,precision,recall,mAP50,mAP50-95\n1,0.5,0.4,0.3,0.2\n", encoding="utf-8")
        return SimpleNamespace(save_dir=run)

    def val(self, **kwargs):
        self.val_calls.append(kwargs)
        run = Path(kwargs["project"]) / kwargs["name"]
        run.mkdir(parents=True, exist_ok=True)
        (run / "confusion_matrix.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        box = SimpleNamespace(mp=0.81, mr=0.74, map50=0.69, map=0.42, maps=[0.50, 0.40, 0.30, 0.20])
        return SimpleNamespace(
            box=box,
            confusion_matrix=_FakeMatrix([[2, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 3]]),
            save_dir=run,
        )


def test_empty_person_detection_is_not_ready(tmp_path: Path):
    readiness = inspect_person_detection(tmp_path / "datasets")
    assert not readiness.ok
    joined = " ".join(readiness.reasons).lower()
    assert (
        "no images or videos" in joined
        or "no media" in joined
        or "require_media" in joined
        or "missing dataset" in joined
        or "missing" in joined
    )


def test_train_refuses_missing_dataset(tmp_path: Path):
    export = tmp_path / "models" / "person_detection"
    try:
        train_person_detector(
            TrainConfig(export_dir=export, project=tmp_path / "runs"),
            dataset_root=tmp_path / "datasets",
            model_factory=FakeYOLO,
        )
        raise AssertionError("expected DatasetNotReady")
    except DatasetNotReady:
        pass
    assert not (export / "best.pt").exists()


def test_train_refuses_without_test_split(tmp_path: Path):
    paths = _ready_dataset(tmp_path)
    (paths.splits / "test.txt").write_text("", encoding="utf-8")
    try:
        require_ready(tmp_path / "datasets")
        raise AssertionError("expected DatasetNotReady")
    except DatasetNotReady as exc:
        assert any("test" in reason.lower() for reason in exc.reasons)


def test_data_yaml_points_at_split_lists(tmp_path: Path):
    paths = _ready_dataset(tmp_path)
    yaml_path = write_person_detection_yaml(paths, tmp_path / "export" / "data.yaml")
    text = yaml_path.read_text(encoding="utf-8")
    assert "train: train.txt" in text
    assert "test: test.txt" in text
    assert "0: person" in text
    assert str((tmp_path / "export").resolve()) in text
    train_list = (tmp_path / "export" / "train.txt").read_text(encoding="utf-8").splitlines()
    assert train_list
    assert all(Path(row).is_absolute() for row in train_list)
    assert "/images/" in train_list[0]
    assert (paths.root / "images").is_dir()


def test_fake_train_writes_best_model_and_test_metrics(tmp_path: Path):
    _ready_dataset(tmp_path)
    export = tmp_path / "export"
    fake = None

    def factory(weights: str) -> FakeYOLO:
        nonlocal fake
        fake = FakeYOLO(weights)
        return fake

    result = train_person_detector(
        TrainConfig(
            weights="yolov8n.pt",
            epochs=2,
            batch=4,
            imgsz=320,
            device="cpu",
            export_dir=export,
            project=tmp_path / "runs",
        ),
        dataset_root=tmp_path / "datasets",
        model_factory=factory,
    )
    assert result.best_model.is_file()
    assert result.best_model.read_bytes() == b"best-checkpoint"
    assert result.last_checkpoint is not None and result.last_checkpoint.is_file()
    assert fake is not None
    assert fake.train_calls[0]["pretrained"] is True
    assert fake.train_calls[0]["epochs"] == 2
    assert fake.train_calls[0]["batch"] == 4
    assert fake.train_calls[0]["imgsz"] == 320
    assert fake.train_calls[0]["device"] == "cpu"
    assert fake.val_calls[0]["split"] == "test"
    metrics = result.metrics
    assert metrics["precision"] == 0.81
    assert metrics["recall"] == 0.74
    assert metrics["mAP50"] == 0.69
    assert metrics["mAP50-95"] == 0.42
    assert metrics["confusion_matrix"]
    assert (export / "metrics.json").is_file()
    assert (export / "confusion_matrix.png").is_file()
    assert (export / "evaluation.md").is_file()


def test_resolve_device_cpu():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("0") == 0
