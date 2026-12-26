# Person-detection training

Fine-tunes a **COCO-pretrained** Ultralytics YOLO checkpoint (`yolov8n.pt` by
default) on `ai/datasets/person_detection/`. Classes are `person`, `backpack`,
`handbag`, `suitcase`. The detection head is re-initialized for those four
classes; the backbone/neck keep pretrained features (transfer learning).

Training **does not start** if the dataset is missing, unlabeled, or if train
and test share a `video_id`. An empty `images/` folder is not a successful run.
You need at least **three** `video_id`s so train, val, and test can each own
whole clips.

```bash
python -m ai.training --check
python -m ai.training --epochs 50 --batch 8 --imgsz 640 --device auto
python -m ai.training --device cpu --weights yolov8n.pt
python -m ai.training --device 0 --freeze 10
```

`--device auto` uses CUDA if present, else Apple MPS, else CPU.

Outputs (after a real run):

| Path | Contents |
|---|---|
| `ai/models/person_detection/best.pt` | Best checkpoint (copied here) |
| `ai/models/person_detection/last.pt` | Last epoch checkpoint |
| `ai/models/person_detection/metrics.json` | Precision, recall, mAP50, mAP50-95, confusion matrix |
| `ai/models/person_detection/confusion_matrix.png` | Test-set confusion matrix |
| `ai/models/person_detection/evaluation.md` | Short metrics report |
| `ai/models/runs/person_detection/` | Ultralytics run directory |

Evaluation uses `splits/test.txt` only (`model.val(split="test")`), never the
training frames.
