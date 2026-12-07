"""What each part of the re-scorer and of grouping adds (Section 6, Table 2)."""

import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.common import paths
from src.common.dataset import DOMAIN_NAMES, EmbeddingCache, SingleInstanceCache
from src.common.geometry import compute_iou
from src.common.records import Json, load_pickle
from src.evaluation import bootstrap
from src.evaluation.bootstrap import IOU, REPORTED_IOUS, compute_resampled_interval, format_iou_key
from src.evaluation.metrics import (
    ImageRecord,
    Ranked,
    compute_arm_ap,
    compute_image_true_positives,
    compute_weighted_ap,
    rank_detections,
)
from src.method import grouping, ontology, rescoring
from src.method.ontology import Band
from src.method.rescoring import ImageNodes

LayoutIntervals = Mapping[str, Mapping[str, Band]]  # as ontology.LAYOUT_INTERVALS
RankedArms = dict[str, dict[float, list[Ranked]]]  # per arm and IoU, per seed
ApArms = dict[str, dict[float, NDArray[np.float64]]]  # per arm and IoU

WITHOUT_INTERVALS = "_Ominus"  # suffix of an arm computed under the copy of O without intervals
INTERVAL_AXIOM = re.compile(
    r"[ \t]*<rdfs:subClassOf>\s*<owl:Restriction>\s*"
    r'<owl:onProperty rdf:resource="#layoutInterval(?:Start|End)"/>\s*'
    r"<owl:hasValue[^>]*>[^<]*</owl:hasValue>\s*</owl:Restriction>\s*"
    r"</rdfs:subClassOf>\r?\n"
)
INTERVAL_AXIOM_COUNT = 24  # the layout interval axioms of O

RAW = "raw"  # the detector scores, which build_arms_from_probabilities adds
RESCORED_ARMS = ("gnn", "det", "frame_ctx", "struct", "gnn" + WITHOUT_INTERVALS)
RESCORING_CONTRASTS = (
    ("gnn", "frame_ctx"),
    ("gnn", "gnn" + WITHOUT_INTERVALS),
    ("gnn", "struct"),
    ("gnn", "det"),
)
FIRST_SEED_INTERVAL = ("gnn", RAW)  # with an interval over the images of the first seed

FIRST_RULE = grouping.RULES[0]
GROUPING_ARMS = (
    "chance",
    "appearance_prox",
    "learned_app",
    "learned",
    "learned" + WITHOUT_INTERVALS,
)
ACCURACY_ARMS = ("chance", "appearance", "geometry", "learned")
# the grouping contrasts of Table 1; the first is also in Table 2
GROUPING_CONTRASTS = (
    ("learned", "learned_app"),
    ("learned", "learned_geomapp"),
    ("learned", "learned_app_prox"),
    ("learned_geomapp", "learned_app_prox"),
    ("appearance_prox", "appearance"),
)
INTERVAL_CONTRAST = ("learned", "learned" + WITHOUT_INTERVALS)  # in Table 2 only


def write_ontology_copy() -> Path:
    with paths.ONTOLOGY.open(encoding="utf-8", newline="") as f:
        text = f.read()
    stripped, removed = INTERVAL_AXIOM.subn("", text)
    assert removed == INTERVAL_AXIOM_COUNT, (
        f"expected {INTERVAL_AXIOM_COUNT} interval axioms in {paths.ONTOLOGY}, found {removed}"
    )
    copy_path = paths.ONTOLOGY_WITHOUT_INTERVALS
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    with copy_path.open("w", encoding="utf-8", newline="") as f:
        f.write(stripped)
    return copy_path


def load_intervals_without_axioms() -> LayoutIntervals:
    return ontology.read_knowledge(*ontology.open_ontologies(write_ontology_copy()))[
        "LAYOUT_INTERVALS"
    ]


def find_owners(images: Sequence[ImageRecord]) -> list[tuple[int, int, int]]:
    """Return (image, detection, owner) of every detection matching an annotated part.

    The owner is the instance of the annotated part of the same class with the
    largest IoU of at least 0.30; of equal IoU, the last one.
    """
    rows = []
    for k, image in enumerate(images):
        truth = [(label.rsplit("@", 1), box) for label, box in image["gt"]]
        for j, (label, _confidence, box) in enumerate(image["sys"][FIRST_RULE]):
            part, best_iou, owner = label.rsplit("@", 1)[0], IOU, None
            for (truth_part, instance), annotated in truth:
                if truth_part == part and (iou := compute_iou(box, annotated)) >= best_iou:
                    best_iou, owner = iou, int(instance)
            if owner is not None:
                rows.append((k, j, owner))
    return rows


def compute_accuracy(
    images: Sequence[ImageRecord], rows: Sequence[tuple[int, int, int]], arm: str
) -> float:
    correct = sum(
        images[k]["sys"][arm][j][0].rsplit("@", 1)[1] == str(owner) for k, j, owner in rows
    )
    return correct / len(rows)


def ablate_grouping() -> Json:
    """Return the grouping part of Table 2 and the grouping comparisons of Table 1.

    ``learned_Ominus`` is ``learned`` under the intervals of the copy of O without interval axioms.
    """
    intervals_without_axioms = load_intervals_without_axioms()
    images, parts = grouping.assign_test_images(
        DOMAIN_NAMES, models=grouping.load_grouping_models("owlv2")
    )
    images_without_intervals = grouping.assign_test_images(
        DOMAIN_NAMES,
        layout_intervals=intervals_without_axioms,
        models=grouping.load_grouping_models("owlv2_without_intervals"),
    )[0]
    for image, other_image in zip(images, images_without_intervals, strict=True):
        image["sys"] = {
            **image["sys"],
            "learned" + WITHOUT_INTERVALS: other_image["sys"]["learned"],
        }
    rows = find_owners(images)
    contrasts = {
        **bootstrap.compute_paired_contrasts(images, GROUPING_CONTRASTS),
        **bootstrap.compute_paired_contrasts(images, [INTERVAL_CONTRAST], ious=REPORTED_IOUS),
    }
    return {
        "core": {
            "n_img": len(images),
            "ceiling": {
                format_iou_key(iou): compute_arm_ap(parts, "ceiling", iou) for iou in REPORTED_IOUS
            },
            "ap": bootstrap.compute_ap_table(images, GROUPING_ARMS, ious=REPORTED_IOUS),
            "accuracy": {arm: compute_accuracy(images, rows, arm) for arm in ACCURACY_ARMS},
        },
        "contrasts": {pair: {"ap": contrast} for pair, contrast in contrasts.items()},
    }


def rank_arms(
    records: Sequence[ImageNodes], scores: Mapping[str, NDArray[np.float32]]
) -> RankedArms:
    out: RankedArms = {}
    for seed_index in range(len(next(iter(scores.values())))):
        images = rescoring.build_arms_from_probabilities(
            records, {arm: arm_scores[seed_index] for arm, arm_scores in scores.items()}
        )
        for arm in (RAW, *scores):
            for iou in REPORTED_IOUS:
                hits = [
                    compute_image_true_positives(image["sys"][arm], image["gt"], iou)
                    for image in images
                ]
                out.setdefault(arm, {}).setdefault(iou, []).append(rank_detections(hits))
    return out


def compute_weighted_arm_aps(
    ranked: RankedArms, weights: NDArray[np.float64], gt_counts: NDArray[np.float64]
) -> ApArms:
    """Return the AP of every arm per seed (rows) and weighting of the images (columns)."""
    return {
        arm: {
            iou: np.array(
                [
                    [
                        compute_weighted_ap(seed_ranked, weighting, float(weighting @ gt_counts))
                        for weighting in weights
                    ]
                    for seed_ranked in per_seed
                ]
            )
            for iou, per_seed in by_iou.items()
        }
        for arm, by_iou in ranked.items()
    }


def draw_seeds(n_seeds: int) -> NDArray[np.int64]:
    rng = random.Random(bootstrap.BOOTSTRAP_SEED + 1)
    return np.array(
        [[rng.randrange(n_seeds) for _ in range(n_seeds)] for _ in range(bootstrap.BOOTSTRAP_DRAWS)]
    )


def compute_contrast(
    ap: ApArms, resampled: ApArms, pair: tuple[str, str], draws: NDArray[np.int64]
) -> dict[str, Json]:
    """Return a contrast of two arms at every IoU key.

    The interval over seeds and images resamples the images, then for each resample
    draws the seeds and averages the difference of the drawn seeds.
    """
    arm_a, arm_b = pair
    out: dict[str, Json] = {}
    for iou in REPORTED_IOUS:
        per_seed = ap[arm_a][iou][:, 0] - ap[arm_b][iou][:, 0]
        bootstrap_differences = resampled[arm_a][iou] - resampled[arm_b][iou]  # seed by resample
        joint_differences = bootstrap_differences[draws, np.arange(len(draws))[:, None]].mean(
            axis=1
        )
        out[format_iou_key(iou)] = {
            "mean": float(per_seed.mean()),
            "seeds_and_images": compute_resampled_interval(joint_differences),
        }
    return out


def compute_first_seed_contrast(resampled: ApArms, pair: tuple[str, str]) -> dict[str, Json]:
    """Return a contrast of two arms at every IoU key, over the images of the first seed."""
    arm_a, arm_b = pair
    return {
        format_iou_key(iou): {
            "first_seed_images": compute_resampled_interval(
                resampled[arm_a][iou][0] - resampled[arm_b][iou][0]
            )
        }
        for iou in REPORTED_IOUS
    }


def load_test_images() -> tuple[list[ImageNodes], NDArray[np.float64]]:
    test_images: list[ImageNodes] = []
    for domain in DOMAIN_NAMES:
        store: SingleInstanceCache = load_pickle(paths.get_single_instance_path(domain))
        embeddings: EmbeddingCache = load_pickle(paths.get_embedding_path(domain))
        test_images += rescoring.build_image_records(
            store, embeddings, ontology.DOMAINS[domain], "test"
        )
    return test_images, np.array([len(record["gt"]) for record in test_images], dtype=np.float64)


def ablate_rescoring() -> Json:
    test_images, gt_counts = load_test_images()
    with np.load(paths.RESCORER_VARIANTS) as stored_scores:
        scores = {arm: stored_scores[arm] for arm in RESCORED_ARMS}
        draws = draw_seeds(len(stored_scores["seeds"]))
    ranked = rank_arms(test_images, scores)
    ap = compute_weighted_arm_aps(ranked, np.ones((1, len(test_images))), gt_counts)
    # the raw scores do not depend on the seed and enter only the interval of the first seed
    first_seed_raw = {iou: per_seed[:1] for iou, per_seed in ranked[RAW].items()}
    resampled = compute_weighted_arm_aps(
        {**ranked, RAW: first_seed_raw}, bootstrap.resample_counts(len(test_images)), gt_counts
    )
    return {
        "n_img": len(test_images),
        "arms": {
            arm: {
                format_iou_key(iou): {"mean": float(ap_by_iou[iou].mean())} for iou in REPORTED_IOUS
            }
            for arm, ap_by_iou in ap.items()
        },
        "contrasts": {
            "-".join(FIRST_SEED_INTERVAL): compute_first_seed_contrast(
                resampled, FIRST_SEED_INTERVAL
            ),
            **{
                f"{arm_a}-{arm_b}": compute_contrast(ap, resampled, (arm_a, arm_b), draws)
                for arm_a, arm_b in RESCORING_CONTRASTS
            },
        },
    }
