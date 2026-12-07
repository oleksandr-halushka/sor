"""Recompute the numbers of Section 6 and print them by section of the paper."""

import argparse
import json
import sys
from collections.abc import Callable
from functools import cache
from typing import Any

from src.common import paths
from src.common.dataset import DOMAIN_NAMES
from src.common.records import Json, load_pickle
from src.evaluation import bootstrap, family, intervals
from src.evaluation.metrics import compute_image_true_positives
from src.experiments import ablation, cross_detector, replication, sensitivity

SCORE_THRESHOLD = 0.25
GROUPING_PAIRS = tuple("-".join(pair) for pair in ablation.GROUPING_CONTRASTS)
COMPOSITION_COMPARISONS = {
    "union-all": ("compose_onto-naive_union", "all", ("0.30",)),
    "union-one": ("compose_onto-naive_union", "one", ("0.30",)),
    "union-several": ("compose_onto-naive_union", "several", ("0.30", "0.50")),
    "lower-several": ("compose_onto-lower_bound", "several", ("0.30", "0.50")),
}


def format_interval(node: Json, format_spec: str = "+.3f") -> str:
    return f"[{node['lo']:{format_spec}}, {node['hi']:{format_spec}}]"


def format_p(value: float) -> str:
    if value >= 0.1:
        return f"{value:.3f}"
    if value >= 1e-4:
        return f"{value:.4f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


FORMATS: dict[str, Callable[[Any], str]] = {
    "integer": str,
    "three_decimals": lambda value: f"{value:.3f}",
    "two_decimals": lambda value: f"{value:.2f}",
    "signed_three_decimals": lambda value: f"{value:+.3f}",
    "percent": lambda value: f"{value:.0%}",
    "rounded": lambda value: f"{value:.0f}",
    "count": lambda value: str(len(value)),
    "interval": format_interval,
    "difference_and_interval": lambda node: f"{node['difference']:+.3f} {format_interval(node)}",
    "difference_two_decimals_and_interval": lambda node: (
        f"{node['difference']:+.2f} {format_interval(node)}"
    ),
    "unsigned_difference_and_interval": lambda node: (
        f"{node['difference']:.3f} {format_interval(node, '.3f')}"
    ),
    "point_and_interval": lambda node: f"{node['point']:+.3f} {format_interval(node)}",
    "mean_and_interval": lambda node: (
        f"{node['mean']:+.3f} {format_interval(node['seeds_and_images'])}"
    ),
    "ap_and_interval": lambda node: f"{node['ap']:.3f} [{node['ci'][0]:.3f}, {node['ci'][1]:.3f}]",
    "mean_and_std": lambda node: f"{node['mean']:+.4f} +- {node['std']:.4f}",
    "p_and_adjusted_p": lambda node: f"{format_p(node['p'])} {format_p(node['q'])}",
}


def compute_grouping_record() -> Json:
    section = ablation.ablate_grouping()
    accuracy, ap = section["core"]["accuracy"], section["core"]["ap"]
    points = {
        "over_containment": 100 * (accuracy["learned"] - accuracy["geometry"]),
        "over_appearance": 100 * (accuracy["learned"] - accuracy["appearance"]),
    }
    over_chance = ap["learned"]["0.30"] - ap["chance"]["0.30"]
    return {**section, "points": points, "over_chance": over_chance}


def compute_count_record() -> Json:
    counts: dict[str, dict[str, int]] = {"single": {}, "multi": {}}
    for domain in DOMAIN_NAMES:
        single = load_pickle(paths.get_single_instance_path(domain))
        counts["single"][domain] = sum(split == "test" for split, _name in single)
        multi = load_pickle(paths.get_multi_instance_path(domain))
        counts["multi"][domain] = sum(split == "test" for split, _name in multi)
    return counts


def compute_operating_record() -> Json:
    images = load_pickle(paths.RESCORING_REFERENCE)
    annotated = sum(len(image["gt"]) for image in images)
    out = {}
    for arm in ("raw", "gnn"):
        kept = hits = 0
        for image in images:
            detections = [
                detection for detection in image["sys"][arm] if detection[1] >= SCORE_THRESHOLD
            ]
            kept += len(detections)
            hits += int(
                compute_image_true_positives(detections, image["gt"], bootstrap.IOU)[1].sum()
            )
        out[arm] = {"precision": hits / kept, "recall": hits / annotated}
    return out


def compute_class_record() -> Json:
    return intervals.compute_perclass_gains(load_pickle(paths.RESCORING_REFERENCE))


def compute_seed_record() -> Json:
    with paths.RESCORER_SEED_AP.open(encoding="utf-8") as f:
        per_seed = json.load(f)
    return {
        bootstrap.format_iou_key(iou): family.run_one_sample_ttest(
            [seed["gnn"][str(iou)] - seed["raw"][str(iou)] for seed in per_seed.values()]
        )
        for iou in bootstrap.IOUS
    }


def compute_family_record() -> Json:
    """Return per comparison and IoU key its raw p value and the adjusted one."""
    raw = {"rescorer": {key: ttest["p"] for key, ttest in get_source("seeds").items()}}
    grouping_contrasts = get_source("grouping")["contrasts"]
    for pair in GROUPING_PAIRS:
        raw[pair] = {key: entry["p"] for key, entry in grouping_contrasts[pair]["ap"].items()}
    contrasts = get_source("composition")["contrasts"]
    for name, (pair, subset, keys) in COMPOSITION_COMPARISONS.items():
        raw[name] = {key: contrasts[pair][subset][key]["test"]["p"] for key in keys}
    cells = [(name, key) for name, by_key in raw.items() for key in by_key]
    assert len(cells) == family.FAMILY_SIZE, (
        f"expected {family.FAMILY_SIZE} comparisons, got {len(cells)}"
    )
    adjusted = family.correct_benjamini_hochberg([raw[name][key] for name, key in cells])
    out: Json = {name: {} for name in raw}
    for (name, key), q_value in zip(cells, adjusted, strict=True):
        out[name][key] = {"p": raw[name][key], "q": float(q_value)}
    return out


SOURCES: dict[str, Callable[[], Json]] = {
    "rescoring": ablation.ablate_rescoring,
    "grouping": compute_grouping_record,
    "detectors": cross_detector.compute,
    "composition": replication.compute,
    "sensitivity": sensitivity.compute,
    "jitter": sensitivity.compute_jitter,
    "counts": compute_count_record,
    "operating": compute_operating_record,
    "classes": compute_class_record,
    "seeds": compute_seed_record,
    "family": compute_family_record,
}


@cache
def get_source(source: str) -> Json:
    print(f"computing {source}", file=sys.stderr, flush=True)
    return SOURCES[source]()


def descend(node: Any, keys: list[str]) -> list[Any]:
    if not keys:
        return [node]
    head, *rest = keys
    if head == "*":
        names = list(node)
    elif head.startswith("{"):
        names = head[1:-1].split(",")
    else:
        names = [head]
    return [leaf for name in names for leaf in descend(node[name], rest)]


def negate_interval(node: Json) -> Json:
    return {"difference": -node["difference"], "lo": -node["hi"], "hi": -node["lo"]}


def compute_row(path: str, format_name: str) -> str:
    """Return the formatted values that a path of results_labels.json names.

    A path starts at a key of SOURCES and goes down the record. ``*`` takes every key,
    ``{a,b}`` the named ones, and a leading ``-`` reverses the sign of an interval.
    """
    source, *keys = path.removeprefix("-").split("/")
    leaves = descend(get_source(source), keys)
    if path.startswith("-"):
        leaves = [negate_interval(leaf) for leaf in leaves]
    return " ".join(FORMATS[format_name](leaf) for leaf in leaves)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute the numbers of Section 6.")
    parser.add_argument("--section", help="run only the section whose name starts with this")
    parser.add_argument("--jitter", action="store_true", help="include the slow jitter rows")
    arguments = parser.parse_args()
    with paths.RESULTS_LABELS.open(encoding="utf-8") as f:
        sections: dict[str, list[dict[str, str]]] = json.load(f)
    shown = {
        name: rows for name, rows in sections.items() if name.startswith(arguments.section or "")
    }
    if not shown:
        parser.error(f"no section starts with {arguments.section!r}: {', '.join(sections)}")
    skipped = 0
    for name, rows in shown.items():
        print(f"\n{name}")
        for row in rows:
            if row["path"].startswith("jitter/") and not arguments.jitter:
                skipped += 1
                continue
            print(f"  {row['label']:<44} {compute_row(row['path'], row['format'])}")
    if skipped:
        print(
            f"\nskipped the jittered-interval rows ({skipped}), run with --jitter to include them"
        )
    return 0
