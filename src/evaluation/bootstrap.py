"""Paired image bootstrap of the AP difference of two arms (Section 5, statistical testing)."""

import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from src.common.records import Json
from src.evaluation.metrics import (
    ImageRecord,
    collect_predictions,
    compute_arm_ap,
    compute_fast_ap,
    compute_image_true_positives,
    compute_micro_ap,
)

Contributions = dict[str, dict[float, list[tuple[NDArray[np.float64], NDArray[np.float64]]]]]

IOU = 0.30
IOUS = (IOU, 0.50)
# what is reported at one IoU, except the grouping contrasts of Table 1, which take both
REPORTED_IOUS = (IOU,)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20260701
# the fast AP of the contributions and the reference AP agree within this
FAST_AP_TOLERANCE = 1e-6


def format_iou_key(iou: float) -> str:
    return f"{iou:.2f}"


def compute_resampled_interval(resampled_values: NDArray[np.float64]) -> Json:
    sorted_values = np.sort(resampled_values)
    p = 2.0 * min(float((resampled_values <= 0).mean()), float((resampled_values >= 0).mean()))
    return {
        "point": float(resampled_values.mean()),
        "lo": float(sorted_values[int(0.025 * len(resampled_values))]),
        "hi": float(sorted_values[int(0.975 * len(resampled_values))]),
        "p": min(1.0, max(p, 1.0 / len(resampled_values))),
    }


def compute_ap_table(
    images: Sequence[ImageRecord], arms: Sequence[str], *, ious: Sequence[float] = IOUS
) -> dict[str, dict[str, float]]:
    return {
        arm: {format_iou_key(iou): compute_arm_ap(images, arm, iou) for iou in ious} for arm in arms
    }


def collect_image_contributions(
    images: Sequence[ImageRecord], arms: Sequence[str], *, ious: Sequence[float] = IOUS
) -> tuple[Contributions, NDArray[np.float64]]:
    gt_counts = np.array([len(image["gt"]) for image in images], dtype=np.float64)
    contributions = {
        arm: {
            iou: [
                compute_image_true_positives(image["sys"][arm], image["gt"], iou)
                for image in images
            ]
            for iou in ious
        }
        for arm in arms
    }
    for arm in arms:  # exactness check vs compute_micro_ap on the full set
        for iou in ious:
            confidences = np.concatenate(
                [contribution[0] for contribution in contributions[arm][iou]]
            )
            tp = np.concatenate([contribution[1] for contribution in contributions[arm][iou]])
            fast_ap = compute_fast_ap(confidences, tp, gt_counts.sum())
            reference_ap = compute_micro_ap(*collect_predictions(images, arm), iou)
            assert abs(fast_ap - reference_ap) < FAST_AP_TOLERANCE, (
                f"MISMATCH {arm}@{iou}: {fast_ap} vs {reference_ap}"
            )
    return contributions, gt_counts


def resample_draws(n_images: int) -> list[NDArray[np.int64]]:
    """Return the images drawn in each resample, as ``compute_paired_contrasts`` draws them."""
    rng = random.Random(BOOTSTRAP_SEED)
    return [
        np.fromiter(
            (rng.randrange(n_images) for _ in range(n_images)), dtype=np.int64, count=n_images
        )
        for _ in range(BOOTSTRAP_DRAWS)
    ]


def resample_counts(n_images: int) -> NDArray[np.float64]:
    out = np.zeros((BOOTSTRAP_DRAWS, n_images))
    for resample, drawn in enumerate(resample_draws(n_images)):
        out[resample] = np.bincount(drawn, minlength=n_images)
    return out


def compute_drawn_ap(
    contributions: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    gt_counts: NDArray[np.float64],
    drawn: NDArray[np.int64],
) -> float:
    drawn_indices = drawn.tolist()
    return compute_fast_ap(
        np.concatenate([contributions[i][0] for i in drawn_indices]),
        np.concatenate([contributions[i][1] for i in drawn_indices]),
        float(gt_counts[drawn_indices].sum()),
    )


def compute_paired_contrasts(
    images: Sequence[ImageRecord], pairs: Sequence[tuple[str, str]], *, ious: Sequence[float] = IOUS
) -> dict[str, dict[str, Json]]:
    """Return per pair of arms and IoU key the AP difference with its interval."""
    arms = sorted({arm for pair in pairs for arm in pair})
    contributions, gt_counts = collect_image_contributions(images, arms, ious=ious)
    ap_table = compute_ap_table(images, arms, ious=ious)
    draws = resample_draws(len(gt_counts))
    out: dict[str, dict[str, Json]] = {}
    for arm_a, arm_b in pairs:
        out[f"{arm_a}-{arm_b}"] = {}
        for iou in ious:
            differences = np.array(
                [
                    compute_drawn_ap(contributions[arm_a][iou], gt_counts, drawn)
                    - compute_drawn_ap(contributions[arm_b][iou], gt_counts, drawn)
                    for drawn in draws
                ]
            )
            iou_key = format_iou_key(iou)
            out[f"{arm_a}-{arm_b}"][iou_key] = {
                "difference": ap_table[arm_a][iou_key] - ap_table[arm_b][iou_key],
                **compute_resampled_interval(differences),
            }
    return out
