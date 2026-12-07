"""Composition of a whole from detected parts under the layout intervals (Algorithm 1)."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from src.common.dataset import extract_part_name
from src.common.geometry import Box, LabelledBox, ScoredBox, suppress_scored_boxes
from src.evaluation.metrics import ImageRecord
from src.method.ontology import NO_INTERVAL, Band, read_template

Intervals = Mapping[str, Sequence[float]]
Hypothesis = tuple[float, list[float], list[LabelledBox]]

QUADRUPED = read_template("Quadruped")  # what the ontology states for the withheld species
# PARTS and ANIMAL_DOMAINS hold the sets of the ontology in a fixed order: the order sets
# the prompt order of the cached detections and the image order of the bootstraps
PARTS = ["leg", "ear", "eye", "head", "torso", "tail"]
WHOLE_LABEL = "whole"  # the one class of the whole-object AP
ANIMAL_DOMAINS = ["dog", "cat", "horse", "cow", "sheep"]
if not (set(PARTS) == QUADRUPED.parts and set(ANIMAL_DOMAINS) == QUADRUPED.species):
    raise ValueError("PARTS or ANIMAL_DOMAINS differ from the sets the ontology states")


class CompositionRecord(TypedDict):
    W: int
    H: int
    parts: list[LabelledBox]  # generic part prompts, after suppression per prompt
    whole_animal: list[ScoredBox]  # the generic word: the lower bound
    whole_species: list[ScoredBox]  # the species name: the upper bound
    gt_wholes: list[list[float]]  # boxes of the annotated wholes


# the composition cache of a class, keyed by file name
CompositionCache = dict[str, CompositionRecord]


def select_bands(parts_subset: Iterable[str]) -> dict[str, Band]:
    return {part: QUADRUPED.bands[part] for part in parts_subset}


@dataclass(frozen=True)
class CompositionConstants:
    """Constants and part-type sets of Algorithm 1.

    The defaults are the values the paper reports. ``vertical_tolerance`` widens the layout
    interval of a part at both ends, in fractions of the extent height. ``horizontal_tolerance``
    bounds the distance of a part centre from the seed centre, in extent widths. The extent
    width is the larger of ``seed_width_factor`` times the seed width and ``body_width_factor``
    times the extent height. ``floor`` is the smallest share of the extent height that the
    interval of a seed is taken to span. ``bonus_weight`` is the score bonus per distinct part
    type beyond the first. A better hypothesis suppresses another at ``nms_iou`` or above
    (``math.inf``: never), and ``topk`` hypotheses are kept (``math.inf``: all). A part of
    ``seed_types`` opens a hypothesis, and a hypothesis must contain every type of
    ``required_types``. Both sets are those that ``src.method.ontology.read_template`` selects
    from the part counts of O.
    """

    vertical_tolerance: float = 0.20
    horizontal_tolerance: float = 0.75
    seed_width_factor: float = 1.2
    body_width_factor: float = 1.1
    floor: float = 0.30
    bonus_weight: float = 0.12
    nms_iou: float = 0.5
    topk: float = 8
    seed_types: frozenset[str] = QUADRUPED.seed_types
    required_types: frozenset[str] = QUADRUPED.required_types


DEFAULT_CONSTANTS = CompositionConstants()


def estimate_whole(
    seed_part: str, seed_box: Box, bands: Intervals, constants: CompositionConstants
) -> tuple[float, float, float, float]:
    """Return the body extent ``(centre x, top, width, height)`` that a seed part implies.

    It only gates which parts may join the hypothesis; the box of a hypothesis is the envelope
    of its members. ``bands`` are in fractions of the height of the whole.
    """
    lo, hi = bands.get(seed_part, NO_INTERVAL)
    seed_height = max(1.0, seed_box[3] - seed_box[1])
    seed_width = max(1.0, seed_box[2] - seed_box[0])
    span = max(constants.floor, hi - lo)
    whole_height = seed_height / span
    top = seed_box[1] - lo * whole_height
    seed_centre_x = (seed_box[0] + seed_box[2]) / 2.0
    whole_width = max(
        seed_width * constants.seed_width_factor, whole_height * constants.body_width_factor
    )
    return seed_centre_x, top, whole_width, whole_height


def _generate_hypotheses(
    parts: Sequence[LabelledBox], bands: Intervals, constants: CompositionConstants
) -> list[Hypothesis]:
    seeds = sorted(
        [
            (candidate_word, candidate_score, candidate_box)
            for (candidate_word, candidate_score, candidate_box) in parts
            if candidate_word in constants.seed_types
        ],
        key=lambda detection: detection[1],
        reverse=True,
    )
    hypotheses: list[Hypothesis] = []
    for seed_part, seed_score, seed_box in seeds:
        seed_centre_x, top, whole_width, whole_height = estimate_whole(
            seed_part, seed_box, bands, constants
        )
        members: list[LabelledBox] = [(seed_part, seed_score, seed_box)]
        present = {seed_part}
        for part_word, part_score, part_box in parts:
            if part_box is seed_box:
                continue
            part_centre_y = (part_box[1] + part_box[3]) / 2.0
            part_centre_x = (part_box[0] + part_box[2]) / 2.0
            relative_y = (part_centre_y - top) / max(1.0, whole_height)
            lo, hi = bands.get(part_word, NO_INTERVAL)
            if (lo - constants.vertical_tolerance) <= relative_y <= (
                hi + constants.vertical_tolerance
            ) and abs(
                part_centre_x - seed_centre_x
            ) <= constants.horizontal_tolerance * whole_width:
                members.append((part_word, part_score, part_box))
                present.add(part_word)
        if not constants.required_types <= present:
            continue
        box = [
            min(member[2][0] for member in members),
            min(member[2][1] for member in members),
            max(member[2][2] for member in members),
            max(member[2][3] for member in members),
        ]
        mean_confidence = sum(member[1] for member in members) / len(members)
        bonus = 1.0 + constants.bonus_weight * (len(present) - 1)
        hypotheses.append((mean_confidence * bonus, box, members))
    return hypotheses


def compose(
    parts: Sequence[LabelledBox],
    bands: Intervals,
    constants: CompositionConstants = DEFAULT_CONSTANTS,
) -> list[ScoredBox]:
    """Compose whole-object boxes from part detections (Algorithm 1), best score first.

    ``bands`` are layout intervals ``(lo, hi)`` in fractions of the height of the whole.
    """
    return [(score, box) for score, box, _members in compose_with_members(parts, bands, constants)]


def compose_with_members(
    parts: Sequence[LabelledBox],
    bands: Intervals,
    constants: CompositionConstants = DEFAULT_CONSTANTS,
) -> list[Hypothesis]:
    """Return the hypotheses of ``compose`` as ``(score, box, members)``, seed first in members."""
    hypotheses = _generate_hypotheses(parts, bands, constants)
    # suppress_scored_boxes returns the box objects it is given, so a kept box finds its
    # hypothesis by identity
    by_box = {id(hypothesis[1]): hypothesis for hypothesis in hypotheses}
    kept = suppress_scored_boxes(
        [(score, box) for score, box, _members in hypotheses],
        iou_threshold=constants.nms_iou,
        topk=constants.topk,
    )
    return [by_box[id(box)] for _score, box in kept]


def build_naive_union(parts: Sequence[LabelledBox]) -> list[ScoredBox]:
    """Return the naive union.

    It is the envelope of the most confident detection of each type.

    One detection per type, because the envelope of all detections is blown up to the frame by
    the many false detections of low confidence.
    """
    by_type: dict[str, list[ScoredBox]] = {}
    for part_word, score, box in parts:
        by_type.setdefault(part_word, []).append((score, box))
    if not by_type:
        return []
    best = [
        best_entry
        for type_detections in by_type.values()
        for best_entry in sorted(
            type_detections, key=lambda scored_box: scored_box[0], reverse=True
        )[:1]
    ]
    boxes = [box for (_score, box) in best]
    return [
        (
            max(score for (score, _box) in best),
            [
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ],
        )
    ]


def build_image_record(record: CompositionRecord, bands: Intervals) -> ImageRecord:
    parts = [(extract_part_name(label), score, box) for (label, score, box) in record["parts"]]
    systems: dict[str, list[LabelledBox]] = {
        "lower_bound": [(WHOLE_LABEL, score, box) for (score, box) in record["whole_animal"]],
        "upper_bound": [(WHOLE_LABEL, score, box) for (score, box) in record["whole_species"]],
        "compose_onto": [(WHOLE_LABEL, score, box) for (score, box) in compose(parts, bands)],
        "naive_union": [(WHOLE_LABEL, score, box) for (score, box) in build_naive_union(parts)],
    }
    return {"sys": systems, "gt": [(WHOLE_LABEL, box) for box in record["gt_wholes"]]}
