"""Axis-aligned boxes ``[x1, y1, x2, y2]`` in pixels: overlap, suppression, expansion."""

from collections.abc import Sequence

Box = Sequence[float]
ScoredBox = tuple[float, Box]
LabelledBox = tuple[str, float, Box]


def compute_iou(box_a: Box, box_b: Box) -> float:
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    overlap_width, overlap_height = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    intersection = overlap_width * overlap_height
    union_area = (
        (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        - intersection
    )
    return intersection / union_area if union_area > 0 else 0.0


def suppress_per_class(
    detections: Sequence[LabelledBox], iou_threshold: float = 0.5
) -> list[LabelledBox]:
    """Greedy NMS run per class; the output is grouped by class, in order of first appearance."""
    by_class: dict[str, list[LabelledBox]] = {}
    for detection in detections:
        by_class.setdefault(detection[0], []).append(detection)
    out: list[LabelledBox] = []
    for group in by_class.values():
        kept: list[LabelledBox] = []
        for detection in sorted(group, key=lambda candidate: candidate[1], reverse=True):
            if all(
                compute_iou(detection[2], kept_detection[2]) < iou_threshold
                for kept_detection in kept
            ):
                kept.append(detection)
        out.extend(kept)
    return out


def suppress_scored_boxes(
    detections: Sequence[ScoredBox], iou_threshold: float, topk: float
) -> list[ScoredBox]:
    """Greedy NMS of ``(score, box)`` pairs by falling score, ties in input order.

    ``topk`` is tested after each box is kept, so a cap below 1 still keeps the best box;
    ``math.inf`` lifts the cap, and as ``iou_threshold`` it suppresses nothing.
    """
    kept: list[ScoredBox] = []
    for score, box in sorted(detections, key=lambda scored_box: scored_box[0], reverse=True):
        if all(compute_iou(box, kept_box) < iou_threshold for (_score, kept_box) in kept):
            kept.append((score, box))
        if len(kept) >= topk:
            break
    return kept


def compute_area(box: Box) -> float:
    return max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))


def compute_ioa(part: Box, whole: Box) -> float:
    """Return the share of the area of ``part`` that lies inside ``whole``."""
    ix1, iy1 = max(part[0], whole[0]), max(part[1], whole[1])
    ix2, iy2 = min(part[2], whole[2]), min(part[3], whole[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return intersection / compute_area(part)


def expand_box(box: Box, fraction: float, width: float, height: float) -> list[float]:
    """Grow a box on every side by ``fraction`` of its width (x) or height (y).

    The box is clipped to the image.
    """
    box_width, box_height = box[2] - box[0], box[3] - box[1]
    return [
        max(0, box[0] - fraction * box_width),
        max(0, box[1] - fraction * box_height),
        min(width, box[2] + fraction * box_width),
        min(height, box[3] + fraction * box_height),
    ]
