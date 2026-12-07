"""Grouping of the test images on three other detector configurations (Section 6.2)."""

from collections.abc import Sequence

from src.common.dataset import DOMAIN_NAMES
from src.common.records import Json
from src.evaluation import bootstrap, intervals
from src.evaluation.bootstrap import IOU, REPORTED_IOUS
from src.evaluation.metrics import ImageRecord, compute_arm_ap
from src.method import grouping

# per detector configuration, the arms whose AP is reported with an interval
INTERVAL_ARMS = {
    "gdino": ("chance", "appearance", "config", "learned"),
    "gdino_per_prompt": ("chance", "appearance", "config", "learned"),
    "yolo": ("learned",),
}
CEILING_DETECTORS = ("yolo",)  # the configurations whose instance-agnostic AP is reported
CONTRAST = ("learned", "learned_app")


def compute_arm_intervals(images: Sequence[ImageRecord], arms: Sequence[str]) -> dict[str, Json]:
    contributions, gt_counts = bootstrap.collect_image_contributions(
        images, arms, ious=REPORTED_IOUS
    )
    return {
        arm: {
            "ap": compute_arm_ap(images, arm, IOU),
            "ci": list(intervals.compute_arm_interval(contributions, gt_counts, arm, IOU)),
        }
        for arm in arms
    }


def evaluate_grouping(detector: str) -> Json:
    images, parts = grouping.assign_test_images(
        DOMAIN_NAMES, detector, models=grouping.load_grouping_models(detector)
    )
    contrasts = bootstrap.compute_paired_contrasts(images, [CONTRAST], ious=REPORTED_IOUS)
    out: Json = {
        "arm_intervals": compute_arm_intervals(images, INTERVAL_ARMS[detector]),
        "contrasts": {pair: {"ap": contrast} for pair, contrast in contrasts.items()},
    }
    if detector in CEILING_DETECTORS:
        ceiling = compute_arm_ap(parts, "ceiling", IOU)
        out["core"] = {"ceiling": {bootstrap.format_iou_key(IOU): ceiling}}
    return out


def compute() -> Json:
    return {detector: evaluate_grouping(detector) for detector in INTERVAL_ARMS}
