from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    class_id: int
    label: str
    confidence: float
    missed: int = 0
    history: list[tuple[int, int]] = field(default_factory=list)
    label_votes: list[tuple[int, str]] = field(default_factory=list)


def normalize_bbox(box) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return float(x1), float(y1), float(x2), float(y2)


def compute_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = normalize_bbox(box_a)
    bx1, by1, bx2, by2 = normalize_bbox(box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0.0


class IoUTracker:
    def __init__(
        self,
        iou_threshold: float = 0.35,
        max_missed: int = 15,
        trail_len: int = 25,
        vote_window: int = 10,
    ):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.trail_len = trail_len
        self.vote_window = vote_window
        self.next_id = 1
        self.tracks: list[Track] = []

    def update(self, detections: list[dict]) -> list[Track]:
        valid_detections = []
        for det in detections:
            x1, y1, x2, y2 = normalize_bbox(det["bbox"])
            if x2 <= x1 or y2 <= y1:
                continue
            valid_detections.append(
                {
                    **det,
                    "bbox": (x1, y1, x2, y2),
                }
            )

        matched_tracks = set()
        matched_dets = set()
        pairs = []

        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(valid_detections):
                iou = compute_iou(track.bbox, det["bbox"])
                if iou >= self.iou_threshold:
                    # Slight bonus when class matches, without breaking track on 1-frame flips
                    score = iou + (0.15 if det["class_id"] == track.class_id else 0.0)
                    pairs.append((score, t_idx, d_idx))

        pairs.sort(key=lambda item: item[0], reverse=True)

        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            det = valid_detections[d_idx]
            track = self.tracks[t_idx]
            track.bbox = det["bbox"]
            track.confidence = det["confidence"]
            track.missed = 0

            track.label_votes.append((det["class_id"], det["label"]))
            track.label_votes = track.label_votes[-self.vote_window :]
            (majority_cls, majority_label), _ = Counter(track.label_votes).most_common(1)[0]
            track.class_id = majority_cls
            track.label = majority_label

            cx = int((det["bbox"][0] + det["bbox"][2]) / 2)
            cy = int((det["bbox"][1] + det["bbox"][3]) / 2)
            track.history.append((cx, cy))
            track.history = track.history[-self.trail_len :]
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.missed += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for d_idx, det in enumerate(valid_detections):
            if d_idx in matched_dets:
                continue
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            self.tracks.append(
                Track(
                    track_id=self.next_id,
                    bbox=det["bbox"],
                    class_id=det["class_id"],
                    label=det["label"],
                    confidence=det["confidence"],
                    history=[(cx, cy)],
                    label_votes=[(det["class_id"], det["label"])],
                )
            )
            self.next_id += 1

        return [t for t in self.tracks if t.missed == 0]