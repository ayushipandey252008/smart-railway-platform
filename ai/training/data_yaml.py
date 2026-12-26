"""Write an Ultralytics data.yaml that points at video-disjoint split lists."""

from __future__ import annotations

from pathlib import Path

from ..datasets.catalog import TaskPaths, get_task


def write_person_detection_yaml(paths: TaskPaths, destination: Path) -> Path:
    """Write data.yaml plus absolute-path split lists Ultralytics can resolve.

    Dataset ``splits/*.txt`` rows are ``images/<stem>.jpg``. Ultralytics only
    maps those to ``labels/<stem>.txt`` when the image path contains ``/images/``.
    Relative rows like ``images/foo.jpg`` become ``images/foo.txt`` and training
    reports "No labels found". Sidecar lists next to data.yaml use absolute
    image paths; the original dataset split files are not modified.
    """
    spec = get_task("person_detection")
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(spec.classes))
    dest_dir = destination.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        source = paths.splits / f"{split}.txt"
        lines: list[str] = []
        if source.is_file():
            for raw in source.read_text(encoding="utf-8").splitlines():
                relative = raw.strip()
                if not relative:
                    continue
                lines.append(str((paths.root / relative).resolve()))
        (dest_dir / f"{split}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
    destination.write_text(
        (
            "# Generated for Ultralytics. Do not train if readiness checks failed.\n"
            f"path: {dest_dir.resolve()}\n"
            "train: train.txt\n"
            "val: val.txt\n"
            "test: test.txt\n"
            "names:\n"
            f"{names}\n"
        ),
        encoding="utf-8",
    )
    return destination
