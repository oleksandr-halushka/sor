"""Pooled, class-aware average precision of detections (Section 3)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from src.common.geometry import Box, compute_iou

# an image index and a hit flag per detection, by falling score
Ranked = tuple[NDArray[np.int32], NDArray[np.float64]]

Prediction = tuple[int, str, float, Box]
Annotation = tuple[int, str, Box]

RECALL_GRID: NDArray[np.float64] = np.linspace(0.0, 1.0, 101)


class ImageRecord(TypedDict):
    """Predictions per system and annotations of one image."""

    sys: Mapping[str, Sequence[tuple[str, float, Box]]]
    gt: Sequence[tuple[str, Box]]


@dataclass
class _Truth:
    box: Box
    used: bool = False


def collect_predictions(
    images: Sequence[ImageRecord], system: str
) -> tuple[list[Prediction], list[Annotation]]:
    predictions: list[Prediction] = []
    gts: list[Annotation] = []
    for image_index, image in enumerate(images):
        for label, confidence, box in image["sys"][system]:
            predictions.append((image_index, label, confidence, box))
        for label, box in image["gt"]:
            gts.append((image_index, label, box))
    return predictions, gts


def _claim_best(candidates: Sequence[_Truth], box: Box, iou_threshold: float) -> bool:
    best_iou, best_index = 0.0, -1
    for j, truth in enumerate(candidates):
        if truth.used:
            continue
        iou = compute_iou(box, truth.box)
        if iou > best_iou:
            best_iou, best_index = iou, j
    if best_iou >= iou_threshold and best_index >= 0:
        candidates[best_index].used = True
        return True
    return False


def compute_micro_ap(
    predictions: Sequence[Prediction], gts: Sequence[Annotation], iou_threshold: float
) -> float:
    """Average precision pooled over all images and classes, precision sampled at 101 recall levels.

    Predictions by falling confidence each claim the unmatched annotation of their image and
    class with the highest IoU, if it reaches the threshold.
    """
    if not gts or not predictions:
        return 0.0
    truths: dict[tuple[int, str], list[_Truth]] = {}
    for image_index, label, box in gts:
        truths.setdefault((image_index, label), []).append(_Truth(box))
    order = sorted(range(len(predictions)), key=lambda k: predictions[k][2], reverse=True)
    tp = np.zeros(len(predictions))
    fp = np.zeros(len(predictions))
    for rank, k in enumerate(order):
        image_index, label, _confidence, box = predictions[k]
        if _claim_best(truths.get((image_index, label), []), box, iou_threshold):
            tp[rank] = 1
        else:
            fp[rank] = 1
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / len(gts)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
    ap = 0.0
    for recall_level in RECALL_GRID:
        mask = recall >= recall_level
        ap += (precision[mask].max() if np.any(mask) else 0.0) / RECALL_GRID.size
    return float(ap)


def compute_arm_ap(images: Sequence[ImageRecord], arm: str, iou: float) -> float:
    return compute_micro_ap(*collect_predictions(images, arm), iou)


def compute_image_true_positives(
    predictions: Sequence[tuple[str, float, Box]], gts: Sequence[tuple[str, Box]], iou: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the confidence and the 1.0 or 0.0 hit flag of each prediction of one image."""
    confidences = np.array([prediction[1] for prediction in predictions], dtype=np.float64)
    tp = np.zeros(len(predictions), dtype=np.float64)
    truths: dict[str, list[_Truth]] = {}
    for label, box in gts:
        truths.setdefault(label, []).append(_Truth(box))
    order = sorted(range(len(predictions)), key=lambda k: predictions[k][1], reverse=True)
    for k in order:
        label, _confidence, box = predictions[k]
        if _claim_best(truths.get(label, []), box, iou):
            tp[k] = 1.0
    return confidences, tp


def compute_fast_ap(
    confidences: NDArray[np.float64], hits: NDArray[np.float64], n_annotations: float
) -> float:
    """Return the AP from confidences and hit flags.

    A recall level that is never reached counts as precision 0.
    """
    order = np.argsort(-confidences, kind="stable")
    ranked = (np.arange(order.size, dtype=np.int32), hits[order])
    return compute_weighted_ap(ranked, np.ones(order.size), n_annotations)


def rank_detections(
    contributions: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> Ranked:
    confidences = np.concatenate([image_confidences for image_confidences, _hits in contributions])
    hits = np.concatenate([image_hits for _confidences, image_hits in contributions])
    image_indices = np.repeat(
        np.arange(len(contributions)),
        [len(image_confidences) for image_confidences, _hits in contributions],
    )
    order = np.argsort(-confidences, kind="stable")
    return image_indices[order].astype(np.int32), hits[order]


def compute_weighted_ap(
    ranked: Ranked, weights: NDArray[np.float64], n_annotations: float
) -> float:
    """Return the AP when image i counts ``weights[i]`` times, without building the list."""
    image_indices, hits = ranked
    if n_annotations == 0 or hits.size == 0:
        return 0.0
    detection_weights = weights[image_indices]
    tp, fp = np.cumsum(detection_weights * hits), np.cumsum(detection_weights * (1.0 - hits))
    recall = tp / n_annotations
    precision = tp / np.maximum(tp + fp, 1e-9)
    precision_envelope = np.maximum.accumulate(precision[::-1])[::-1]
    grid_index = np.searchsorted(recall, RECALL_GRID, side="left")
    return float(
        np.where(
            grid_index < recall.size,
            precision_envelope[np.clip(grid_index, 0, recall.size - 1)],
            0.0,
        ).mean()
    )
