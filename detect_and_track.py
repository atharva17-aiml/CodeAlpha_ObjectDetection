import argparse
import math
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from tracker import IoUTracker


def parse_source(raw: str):
    try:
        return int(raw)
    except ValueError:
        return raw


def parse_args():
    parser = argparse.ArgumentParser(description="CodeAlpha Task 4: Object Detection & Tracking")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights file")
    parser.add_argument("--device", default=None, help="Inference device (e.g. cpu, 0, mps)")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.35, help="IoU tracking threshold")
    parser.add_argument("--max-missed", type=int, default=15, help="Frames to keep lost tracks")
    parser.add_argument("--output", default="output_tracked.mp4", help="Output MP4 path (empty to skip)")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window")
    return parser.parse_args()


def main():
    args = parse_args()
    source = parse_source(args.source)

    model = YOLO(args.model)
    tracker = IoUTracker(iou_threshold=args.iou, max_missed=args.max_missed)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps_in = raw_fps if raw_fps and math.isfinite(raw_fps) and raw_fps > 0 else 25.0

    writer = None
    if args.output:
        out_path = Path(args.output)
        if out_path.parent and str(out_path.parent) not in ("", "."):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not initialize VideoWriter for: {args.output}")

    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            predict_kwargs = {"conf": args.conf, "verbose": False}
            if args.device:
                predict_kwargs["device"] = args.device

            results = model(frame, **predict_kwargs)[0]
            detections = []

            if results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    label = model.names[cls_id]
                    detections.append(
                        {
                            "bbox": (x1, y1, x2, y2),
                            "class_id": cls_id,
                            "label": label,
                            "confidence": conf,
                        }
                    )

            active_tracks = tracker.update(detections)

            for trk in active_tracks:
                x1, y1, x2, y2 = map(int, trk.bbox)
                color = (
                    (trk.track_id * 53) % 255,
                    (trk.track_id * 97) % 255,
                    (trk.track_id * 151) % 255,
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                caption = f"ID {trk.track_id} | {trk.label} {trk.confidence:.2f}"
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

                for i in range(1, len(trk.history)):
                    cv2.line(frame, trk.history[i - 1], trk.history[i], color, 2)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Active Tracks: {len(active_tracks)}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("CodeAlpha Object Detection & Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()