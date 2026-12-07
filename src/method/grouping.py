"""Grouping of detected parts into detected wholes by a learned compatibility (Section 4.2)."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.common.dataset import Instance, MultiInstanceCache, MultiInstanceRecord, extract_part_name
from src.common.geometry import Box, LabelledBox, ScoredBox, compute_ioa, compute_iou
from src.common.paths import GROUPING_MODELS, get_multi_instance_path
from src.common.records import load_pickle
from src.evaluation.metrics import ImageRecord
from src.method.ontology import LAYOUT_INTERVALS, NO_INTERVAL, Band
from src.method.rescoring import PART_WORD_INDEX, PART_WORDS

# the parts of each test image labelled by every rule, and the same parts without
# assignment (the ceiling)
Evaluation = tuple[list[ImageRecord], list[ImageRecord]]

CHANCE_SEED = 42
# a part is a candidate part of a whole that contains at least this share of its box
CANDIDATE_CONTAINMENT_THRESHOLD = 0.30
# the feature modes of the learned rules, each with its rule
LEARNED_RULES = {
    "full": "learned",
    "app": "learned_app",
    "app_prox": "learned_app_prox",
    "geom_app": "learned_geomapp",
}


class LogisticRegression:
    """Logistic regression on standardised features, with the weights of models/grouping.json."""

    def __init__(
        self, mean: NDArray[np.float64], spread: NDArray[np.float64], weights: NDArray[np.float64]
    ) -> None:
        self.mean = mean
        self.spread = spread
        self.weights = weights

    @classmethod
    def from_stored(cls, stored: Mapping[str, Sequence[float]]) -> Self:
        return cls(
            *(np.array(stored[key], dtype=np.float64) for key in ("mean", "spread", "weights"))
        )

    def predict_probability(self, features: np.ndarray) -> np.ndarray:
        standardised = np.hstack(
            [np.ones((len(features), 1)), (features - self.mean) / self.spread]
        )
        return 1.0 / (1.0 + np.exp(-np.clip(standardised @ self.weights, -30, 30)))


def measure_band_fit(box: Box, whole_box: Box, band: Sequence[float]) -> float:
    """Return 1 for a vertical centre in the interval, else a Gaussian of the gap."""
    whole_height = max(1.0, whole_box[3] - whole_box[1])
    relative_y = ((box[1] + box[3]) / 2.0 - whole_box[1]) / whole_height
    lo, hi = band[0], band[1]
    return (
        1.0
        if lo <= relative_y <= hi
        else float(np.exp(-(((min(abs(relative_y - lo), abs(relative_y - hi))) / 0.25) ** 2)))
    )


RULES = (
    "chance",
    "appearance",
    "appearance_prox",
    "geometry",
    "config",
    "learned_app",
    "learned_app_prox",
    "learned_geomapp",
    "learned",
)


def _standardize(values: ArrayLike) -> NDArray[np.float64]:
    """Z-score within a candidate set (returns zeros if degenerate)."""
    values = np.asarray(values, dtype=float)
    std = values.std()
    return (values - values.mean()) / std if std > 1e-9 else np.zeros(len(values))


@dataclass(frozen=True)
class _PartInScene:
    box: Box
    part: str
    embedding: NDArray[np.float32]
    band: Band
    wholes: Sequence[tuple[float, Box]]
    whole_embeddings: NDArray[np.float32]
    containment: NDArray[np.float64]  # of the part in each whole
    candidates: NDArray[np.intp]  # the wholes that pass the candidate filter


def compute_pair_features(scene: _PartInScene, whole_index: int, mode: str) -> list[float]:
    box, (whole_score, whole_box) = scene.box, scene.wholes[whole_index]
    appearance = [float(scene.embedding @ scene.whole_embeddings[whole_index]), float(whole_score)]
    if mode == "app":
        return appearance
    whole_width = max(1.0, whole_box[2] - whole_box[0])
    whole_height = max(1.0, whole_box[3] - whole_box[1])
    centre_x = (box[0] + box[2]) / 2.0
    centre_y = (box[1] + box[3]) / 2.0
    whole_centre_x = (whole_box[0] + whole_box[2]) / 2.0
    whole_centre_y = (whole_box[1] + whole_box[3]) / 2.0
    relative_x, relative_y = (
        (centre_x - whole_centre_x) / whole_width,
        (centre_y - whole_centre_y) / whole_height,
    )
    if mode == "app_prox":
        return [*appearance, relative_x, relative_y]
    log_size = math.log(
        (abs((box[2] - box[0]) * (box[3] - box[1])) + 1.0) / (whole_width * whole_height + 1.0)
    )
    containment = float(scene.containment[whole_index])
    if mode == "geom_app":
        return [*appearance, relative_x, relative_y, containment, log_size]
    ontology_features = [
        containment,
        measure_band_fit(box, whole_box, scene.band),
        relative_x,
        relative_y,
        log_size,
    ]
    role_one_hot = [0.0] * len(PART_WORDS)
    if scene.part in PART_WORD_INDEX:
        role_one_hot[PART_WORD_INDEX[scene.part]] = 1.0
    return ontology_features + appearance + role_one_hot


def match_instances(whole_detections: Sequence[ScoredBox], gts: Sequence[Instance]) -> list[int]:
    """Return per detected whole the instance it matches at IoU >= 0.5, or -1."""
    out: list[int] = []
    for _score, whole_box in whole_detections:
        best, best_instance = 0.5, -1
        for instance_index, instance in enumerate(gts):
            iou = compute_iou(whole_box, instance["whole_box"])
            if iou >= best:
                best, best_instance = iou, instance_index
        out.append(best_instance)
    return out


def build_scene(
    record: MultiInstanceRecord, part_index: int, intervals: Mapping[str, Band]
) -> _PartInScene:
    label, _confidence, box = record["part_dets"][part_index]
    whole_detections = record["whole_dets"]
    containments = (
        np.array([compute_ioa(box, whole_box) for (_score, whole_box) in whole_detections])
        if whole_detections
        else np.zeros(0)
    )
    part = extract_part_name(label)
    whole_embeddings = record["whole_det_emb"].astype(np.float32)
    return _PartInScene(
        box,
        part,
        record["part_emb"][part_index].astype(np.float32),
        intervals.get(part, NO_INTERVAL),
        whole_detections,
        whole_embeddings,
        containments,
        np.where(containments >= CANDIDATE_CONTAINMENT_THRESHOLD)[0],
    )


def _compute_proximity(box: Box, whole: Box) -> float:
    """Return minus the distance of the centres, in the width and height of the whole.

    A location cue that needs no knowledge of O.
    """
    return -math.hypot(
        ((box[0] + box[2]) / 2.0 - (whole[0] + whole[2]) / 2.0) / max(1.0, whole[2] - whole[0]),
        ((box[1] + box[3]) / 2.0 - (whole[1] + whole[3]) / 2.0) / max(1.0, whole[3] - whole[1]),
    )


def _pick_untrained(scene: _PartInScene, rng: np.random.Generator) -> dict[str, int]:
    candidates, containments = scene.candidates, scene.containment
    similarities = scene.whole_embeddings @ scene.embedding
    proximities = np.array(
        [_compute_proximity(scene.box, whole_box) for _score, whole_box in scene.wholes]
    )
    layout_fits = [
        containments[i] + 0.5 * measure_band_fit(scene.box, scene.wholes[i][1], scene.band)
        for i in candidates
    ]
    return {
        "chance": int(candidates[rng.integers(len(candidates))]),
        "geometry": int(candidates[int(np.argmax(containments[candidates]))]),
        "appearance": int(candidates[int(np.argmax(similarities[candidates]))]),
        "appearance_prox": int(
            candidates[
                int(
                    np.argmax(
                        _standardize(similarities[candidates])
                        + _standardize(proximities[candidates])
                    )
                )
            ]
        ),
        "config": int(candidates[int(np.argmax(layout_fits))]),
    }


def pick_learned(scene: _PartInScene, mode: str, model: LogisticRegression) -> int:
    features = [
        compute_pair_features(scene, int(whole_index), mode) for whole_index in scene.candidates
    ]
    probabilities = model.predict_probability(np.array(features, dtype=np.float64))
    return int(scene.candidates[int(np.argmax(probabilities))])


def assign_image(
    record: MultiInstanceRecord,
    intervals: Mapping[str, Band],
    rng: np.random.Generator,
    models: Mapping[str, LogisticRegression],
) -> tuple[ImageRecord, ImageRecord]:
    """Return the parts of one test image labelled by the instance each rule picks.

    Also the parts without instance. A part without a candidate whole is assigned to none.
    """
    gts = record["gts"]
    instance_of_whole = match_instances(record["whole_dets"], gts)
    rules: dict[str, list[LabelledBox]] = {arm: [] for arm in RULES}
    for j, (label, confidence, box) in enumerate(record["part_dets"]):
        scene = build_scene(record, j, intervals)
        picks: dict[str, int] = {}
        if len(scene.candidates):
            picks = _pick_untrained(scene, rng)
            for mode, rule in LEARNED_RULES.items():
                picks[rule] = pick_learned(scene, mode, models[mode])
        for arm in RULES:
            picked_instance = instance_of_whole[picks[arm]] if picks else -1
            rules[arm].append(
                (
                    f"{label}@{picked_instance}" if picked_instance >= 0 else f"{label}@none",
                    confidence,
                    box,
                )
            )
    truth = [
        (f"{gt_label}@{instance_index}", gt_box)
        for instance_index, instance in enumerate(gts)
        for (gt_label, gt_box) in instance["parts"]
    ]
    parts = [(label, confidence, box) for label, confidence, box in record["part_dets"]]
    agnostic = [(gt_label, gt_box) for instance in gts for (gt_label, gt_box) in instance["parts"]]
    return {"sys": rules, "gt": truth}, {"sys": {"ceiling": parts}, "gt": agnostic}


def load_grouping_models(group: str) -> dict[str, LogisticRegression]:
    """Return the model of every learned rule of a group of models/grouping.json."""
    with GROUPING_MODELS.open(encoding="utf-8") as f:
        stored = json.load(f)[group]
    return {mode: LogisticRegression.from_stored(stored[mode]) for mode in LEARNED_RULES}


def assign_test_images(
    domains: Sequence[str],
    detector: str = "owlv2",
    *,
    layout_intervals: Mapping[str, Mapping[str, Band]] = LAYOUT_INTERVALS,
    models: Mapping[str, LogisticRegression],
) -> Evaluation:
    """Return the parts of every test image labelled by every rule, and without assignment.

    The instance-aware part AP is taken on the labelled parts: a part detection is a true positive
    only when it matches an annotated part (same class, IoU at the threshold) and is assigned to
    the detected whole that matches the owner of that part. The ceiling is the AP of the parts
    without assignment.
    """
    stores: dict[str, MultiInstanceCache] = {
        domain: load_pickle(get_multi_instance_path(domain, detector)) for domain in domains
    }
    rng = np.random.default_rng(CHANCE_SEED)
    rules: list[ImageRecord] = []
    parts: list[ImageRecord] = []
    for domain, store in stores.items():
        intervals = layout_intervals.get(domain, {})
        for (split, _file_name), record in store.items():
            if split == "test":
                rule_image, part_image = assign_image(record, intervals, rng, models)
                rules.append(rule_image)
                parts.append(part_image)
    return rules, parts
