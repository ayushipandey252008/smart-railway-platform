# Video evaluation (existing YOLO detector)

Scores **person detection** and **ByteTrack identities** on clips in
`ai/datasets/person_detection/videos/`. The run **loads** the current
checkpoint for inference and **never trains or writes weights**.

## What is measured

| Metric | When it is measured |
|---|---|
| Person precision / recall (IoU 0.5) | Frames with YOLO ground-truth boxes |
| Confidence distribution (TP vs FP) | Same annotated frames |
| ID switches | Frames with MOT or YOLO-track identities |
| ID consistency | Same tracking annotations |

Unlabelled clips still go through YOLO + ByteTrack so you get annotated MP4s
and JPEG previews. Their numeric metrics are **unavailable**, not zero.
Synthetic / demo / generated footage is never treated as ground truth even if
label files exist.

Predictions on frames **without** labels are ignored for precision and recall
(they are not counted as false positives).

## How to run

From the project root:

```bash
python -m ai.evaluation --check
python -m ai.evaluation
python -m ai.evaluation --weights ai/models/person_detection/best.pt --device cpu
python -m ai.evaluation --max-frames 120 --preview-every 10 --no-video
```

`--check` lists videos and whether real GT exists. It does not load YOLO.

Weights default to `RAILWAY_YOLO_WEIGHTS`, then
`ai/models/person_detection/best.pt` if present, otherwise `yolov8n.pt`.
OpenCV is required to decode video files.

## Outputs

Written under `ai/datasets/person_detection/reports/video_eval/` (gitignored):

| Path | Contents |
|---|---|
| `summary.json` / `summary.md` | Aggregate metrics, measured vs unavailable |
| `<video_id>/report.json` / `report.md` | Per-clip metrics |
| `<video_id>/<video_id>_annotated.mp4` | Boxes and track IDs |
| `<video_id>/previews/*.jpg` | Sample frames |

Each metric is stored as `{ "value": ..., "status": "measured"|"unavailable", "reason": "..." }`.

## Ground truth expected

- Detection: `person_detection/labels/<video_id>_<frame>.txt` YOLO
  `class xc yc w h` (center format). Nested `labels/<video_id>/000001.txt` is
  also accepted. Person class id is `0`.
- Tracking: MOT `person_detection/labels/<video_id>/gt.txt` or
  `ai/datasets/tracking/labels/<video_id>/gt.txt`
  (`frame,id,left,top,width,height,...`). Pixel boxes need `seqinfo.ini`
  (`imWidth` / `imHeight`) or they are normalized from the decoded frame size.
  Optional YOLO-track lines: `class xc yc w h track_id`.

Frame numbers are 1-based and must match OpenCV's frame index.

## What this does not do

- Train, fine-tune, or overwrite `.pt` files
- Treat `sample_crossing`, demo, mock, generated, or synthetic clips as GT
- Change the Streamlit frontend
