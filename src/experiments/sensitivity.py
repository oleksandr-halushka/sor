"""Sensitivity of composition to three constants of Algorithm 1 and to its intervals."""

import dataclasses
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np

from src.common import paths
from src.common.dataset import extract_part_name
from src.common.geometry import Box, LabelledBox
from src.common.records import Json, load_pickle
from src.evaluation import bootstrap
from src.evaluation.metrics import compute_fast_ap, compute_image_true_positives
from src.experiments.replication import REPLICATION_SPLIT, SEVERAL_INSTANCES_MIN
from src.method import composition
from src.method.composition import CompositionCache, CompositionConstants
from src.method.ontology import Band

# the moved values of the two constants over which the largest change of the AP is taken
VERTICAL_TOLERANCES = (0.0, 0.05, 0.10, 0.15, 0.25, 0.30, 0.40, 0.60)
BONUS_WEIGHTS = (0.0, 0.03, 0.06, 0.24, 0.48, 1.0, 10.0)
# compared with the value of the paper on the images with several instances
WIDE_HORIZONTAL_TOLERANCE = 1.5
JITTER_AMPLITUDE = 0.10
JITTER_SEED_OFFSET = 11
JITTER_DRAWS = 200
MIN_INTERVAL_WIDTH = 0.05  # a jittered interval narrower than this is drawn again

Bands = dict[str, Band]


@dataclass
class State:
    """What every configuration reads: the sample and the AP at the constants of the paper."""

    parts: list[list[LabelledBox]]
    gt: list[list[tuple[str, Box]]]
    subsets: dict[str, list[int]]  # the indices of all images and of those with several instances
    reference_ap: dict[str, float]  # composition at the constants of the paper, per subset


def compute_aps(
    state: State, subsets: Sequence[str], bands: Bands, constants: CompositionConstants
) -> dict[str, float]:
    """Return the AP of composition at IoU 0.30 on each named subset of the sample."""
    images = {i for subset in subsets for i in state.subsets[subset]}
    contributions = {
        i: compute_image_true_positives(
            [
                (composition.WHOLE_LABEL, score, box)
                for score, box in composition.compose(state.parts[i], bands, constants)
            ],
            state.gt[i],
            bootstrap.IOU,
        )
        for i in images
    }
    return {
        subset: compute_fast_ap(
            np.concatenate([contributions[i][0] for i in state.subsets[subset]]),
            np.concatenate([contributions[i][1] for i in state.subsets[subset]]),
            float(sum(len(state.gt[i]) for i in state.subsets[subset])),
        )
        for subset in subsets
    }


@cache
def load_state() -> State:
    """Load the sample and compute composition at the constants of the paper.

    The grid and the jitter both start from it.
    """
    parts: list[list[LabelledBox]] = []
    gt: list[list[tuple[str, Box]]] = []
    for domain in composition.ANIMAL_DOMAINS:
        path = paths.get_composition_path(domain, split=REPLICATION_SPLIT)
        store: CompositionCache = load_pickle(path)
        for record in store.values():
            parts.append(
                [(extract_part_name(label), score, box) for (label, score, box) in record["parts"]]
            )
            gt.append([(composition.WHOLE_LABEL, box) for box in record["gt_wholes"]])
    subsets = {
        "all": list(range(len(gt))),
        "several": [i for i, image_gt in enumerate(gt) if len(image_gt) >= SEVERAL_INSTANCES_MIN],
    }
    state = State(parts, gt, subsets, {})
    state.reference_ap = compute_aps(
        state,
        ("all", "several"),
        composition.select_bands(composition.PARTS),
        composition.CompositionConstants(),
    )
    return state


def draw_jittered_bands() -> list[Bands]:
    bands = composition.select_bands(composition.PARTS)
    rng = random.Random(bootstrap.BOOTSTRAP_SEED + JITTER_SEED_OFFSET)
    draws: list[Bands] = []
    for _ in range(JITTER_DRAWS):
        moved: Bands = {}
        for part, (lo, hi) in bands.items():
            while True:
                new_lo = lo + rng.uniform(-JITTER_AMPLITUDE, JITTER_AMPLITUDE)
                new_hi = hi + rng.uniform(-JITTER_AMPLITUDE, JITTER_AMPLITUDE)
                if new_hi - new_lo >= MIN_INTERVAL_WIDTH:
                    break
            moved[part] = (new_lo, new_hi)
        draws.append(moved)
    return draws


def compute() -> Json:
    """Return the AP at two horizontal tolerances and the largest change of the AP.

    The AP is taken on the images with several instances, the change on all images.
    """
    state = load_state()
    paper_constants = composition.CompositionConstants()
    bands = composition.select_bands(composition.PARTS)
    moved = [
        *(
            dataclasses.replace(paper_constants, vertical_tolerance=value)
            for value in VERTICAL_TOLERANCES
        ),
        *(dataclasses.replace(paper_constants, bonus_weight=value) for value in BONUS_WEIGHTS),
    ]
    changes = [
        abs(compute_aps(state, ("all",), bands, constants)["all"] - state.reference_ap["all"])
        for constants in moved
    ]
    wide = dataclasses.replace(paper_constants, horizontal_tolerance=WIDE_HORIZONTAL_TOLERANCE)
    return {
        "horizontal_tolerance": {
            f"{paper_constants.horizontal_tolerance:g}": state.reference_ap["several"],
            f"{WIDE_HORIZONTAL_TOLERANCE:g}": compute_aps(state, ("several",), bands, wide)[
                "several"
            ],
        },
        "largest_change": max(changes),
    }


def compute_jitter() -> Json:
    """Return the smallest and the largest change of the AP of all images under the jitter."""
    state = load_state()
    paper_constants = composition.CompositionConstants()
    differences = [
        compute_aps(state, ("all",), bands, paper_constants)["all"] - state.reference_ap["all"]
        for bands in draw_jittered_bands()
    ]
    return {"min": min(differences), "max": max(differences)}
