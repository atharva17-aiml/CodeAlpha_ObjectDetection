# CodeAlpha Object Detection and Tracking

## Project Overview

A real-time object detection and tracking application built with **OpenCV**, **YOLO (`ultralytics`)**, and a custom **IoU-based tracker** with majority-vote label smoothing as part of the CodeAlpha Artificial Intelligence Internship (Task 4).

The pipeline processes webcam streams or video files, detects objects in each frame, assigns persistent track IDs across frames, draws motion trails, overlays live FPS, and optionally exports an annotated `.mp4` clip.

## Features

- Real-time object detection using YOLO (default: `yolov8n.pt`)
- Custom `IoUTracker` with bounding-box normalization, persistent track IDs, and motion trail visualization
- Majority-vote label smoothing across a rolling window to reduce single-frame class flicker
- Live FPS and active-track count overlay
- Support for webcam input or local video files, plus configurable `--device`, `--iou`, and `--max-missed` flags
- Safe annotated MP4 export (`output_tracked.mp4`) with automatic output-directory creation and headless mode (`--no-display`)

## Technologies Used

- Python
- OpenCV (`opencv-python`)
- Ultralytics YOLO (`ultralytics`)
- NumPy (`numpy`)

## Project Structure

```text
CodeAlpha_ObjectDetection/
|-- detect_and_track.py
|-- tracker.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/atharva17-aiml/CodeAlpha_ObjectDetection.git
```

2. Open the project directory:

```bash
cd CodeAlpha_ObjectDetection
```

3. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run on your default webcam (press `q` to quit):

```powershell
python detect_and_track.py --source 0
```

Run on a video file and save the annotated output:

```powershell
python detect_and_track.py --source sample.mp4 --output outputs/output_tracked.mp4
```

Use a larger YOLO model, custom device, and higher confidence threshold:

```powershell
python detect_and_track.py --source 0 --model yolov8s.pt --device cpu --conf 0.55 --iou 0.35 --max-missed 15
```

### CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--source` | `"0"` | Webcam index (e.g., `0`) or path to a video file |
| `--model` | `"yolov8n.pt"` | YOLO weights file |
| `--device` | `None` | Inference device (e.g., `cpu`, `0`, `mps`) |
| `--conf` | `0.45` | Minimum detection confidence threshold |
| `--iou` | `0.35` | Minimum IoU threshold for track matching |
| `--max-missed` | `15` | Frames to keep lost tracks before removal |
| `--output` | `"output_tracked.mp4"` | Output MP4 path (pass `""` to skip saving) |
| `--no-display` | `False` | Disable the OpenCV preview window |

## How It Works

1. `cv2.VideoCapture` reads frames from a webcam or video file.
2. YOLO performs object detection on each frame above the configured `--conf` threshold.
3. `IoUTracker` normalizes bounding boxes, filters degenerate boxes, matches detections to existing tracks using IoU, and applies a slight class-match bonus so single-frame misclassifications do not break track IDs.
4. A rolling `Counter` majority vote smooths each track's displayed label over the last `10` frames.
5. OpenCV renders bounding boxes, persistent IDs, confidence scores, motion trails, and FPS, and optionally writes frames to an `.mp4` file.

## Limitations & Future Work

- **COCO Class Taxonomy:** Default YOLOv8 weights are trained on 80 COCO classes, which do not include certain objects such as `fish`. Detecting out-of-taxonomy classes requires open-vocabulary models (e.g., `YOLOWorld`) or custom fine-tuned weights.
- **CPU Speed vs. Accuracy:** Smaller models (`yolov8n.pt`) run faster on CPU but may occasionally swap visually similar objects (e.g., bottle vs. remote, dog vs. cat). Stepping up to `yolov8s.pt` or `yolov8m.pt` generally improves accuracy.
- **Future Upgrades:** Compare the custom `IoUTracker` against Ultralytics' built-in trackers (`ByteTrack` / `BoT-SORT`) or add custom YOLO-World prompt configuration via CLI flags.

## Internship Notes

- **Program:** CodeAlpha Artificial Intelligence Internship — Task 4 (Object Detection and Tracking)
- **Repository Naming:** `CodeAlpha_ObjectDetection`
- **Contact:** `www.codealpha.tech` | WhatsApp: `+91 9336576683` | Email: `services@codealpha.tech`, `services.codealpha@gmail.com`

## Author

Atharva Unde