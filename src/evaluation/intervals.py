"""Percentile intervals of the AP and of the gain of re-scoring, by image bootstrap."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.common.records import Json
from src.evaluation.bootstrap import (
    IOU,
    REPORTED_IOUS,
    Contributions,
    compute_drawn_ap,
    compute_paired_contrasts,
    compute_resampled_interval,
    format_iou_key,
    resample_draws,
)
from src.evaluation.metrics import ImageRecord

CLASS_SIZES = [
    ("cat", 221),
    ("dog", 210),
    ("car", 140),
    ("bicycle", 77),
    ("horse", 60),
    ("cow", 27),
    ("sheep", 12),
    ("aeroplane", 130),
]


def compute_arm_interval(
    contributions: Contributions, gt_counts: NDArray[np.float64], arm: str, iou: float = IOU
) -> tuple[float, float]:
    resampled_aps = np.array(
        [
            compute_drawn_ap(contributions[arm][iou], gt_counts, drawn)
            for drawn in resample_draws(len(gt_counts))
        ]
    )
    interval = compute_resampled_interval(resampled_aps)
    return interval["lo"], interval["hi"]


def compute_perclass_gains(images: Sequence[ImageRecord]) -> dict[str, Json]:
    """Return per class the gain of gnn over raw at IoU 0.30 and its interval."""
    if sum(size for _d, size in CLASS_SIZES) != len(images):
        raise ValueError(f"segmentation mismatch: {len(images)}")
    out: dict[str, Json] = {}
    offset = 0
    for domain, size in CLASS_SIZES:
        gain = compute_paired_contrasts(
            images[offset : offset + size], [("gnn", "raw")], ious=REPORTED_IOUS
        )["gnn-raw"][format_iou_key(IOU)]
        offset += size
        out[domain] = {"gain": gain["difference"], "interval": {"lo": gain["lo"], "hi": gain["hi"]}}
    return out
