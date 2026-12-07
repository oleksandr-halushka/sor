"""Composition on the test sample and on the trainval images of the same classes (Section 6.3)."""

from src.common import paths
from src.common.records import Json, load_pickle
from src.evaluation import bootstrap
from src.evaluation.bootstrap import IOU, IOUS, REPORTED_IOUS, format_iou_key
from src.evaluation.metrics import ImageRecord
from src.method import composition
from src.method.composition import CompositionCache

Records = dict[str, list[ImageRecord]]  # per class, the classes in their order

REPLICATION_SPLIT = "trainval"
SAMPLES = {"test": "test", "replication": REPLICATION_SPLIT}  # sample -> split of its images
# an image with at least this many annotated instances is a "several" image
SEVERAL_INSTANCES_MIN = 2
LOWER, UPPER, UNION, COMPOSE = ("lower_bound", "upper_bound", "naive_union", "compose_onto")
PAIRS = ((COMPOSE, UNION), (COMPOSE, LOWER))
# per subset of the test sample, the arms whose AP is reported and the IoUs
AP_TABLES = (
    ("all", (COMPOSE, UNION), REPORTED_IOUS),
    ("one", (COMPOSE, UNION, UPPER), REPORTED_IOUS),
    ("several", (COMPOSE, UNION, LOWER), IOUS),
)
# per sample and subset, the contrasts that are reported and the IoUs
CONTRASTS = (
    ("test", "all", PAIRS[:1], REPORTED_IOUS),
    ("test", "one", PAIRS[:1], REPORTED_IOUS),
    ("test", "several", PAIRS, IOUS),
    ("replication", "several", PAIRS, REPORTED_IOUS),
)


# per contrast, subset, IoU key and sample
Contrasts = dict[str, dict[str, dict[str, dict[str, Json]]]]


def build_class_records(sample: str) -> Records:
    bands = composition.select_bands(composition.PARTS)
    out: Records = {}
    for domain in composition.ANIMAL_DOMAINS:
        path = paths.get_composition_path(domain, split=SAMPLES[sample])
        store: CompositionCache = load_pickle(path)
        out[domain] = [composition.build_image_record(record, bands) for record in store.values()]
    return out


def select_several(images: list[ImageRecord]) -> list[ImageRecord]:
    return [image for image in images if len(image["gt"]) >= SEVERAL_INSTANCES_MIN]


def build_contrast_section(subsets: dict[str, dict[str, list[ImageRecord]]]) -> Contrasts:
    out: Contrasts = {}
    for sample, subset, pairs, ious in CONTRASTS:
        entries = bootstrap.compute_paired_contrasts(subsets[sample][subset], pairs, ious=ious)
        for pair, by_key in entries.items():
            for iou_key, entry in by_key.items():
                by_sample = out.setdefault(pair, {}).setdefault(subset, {}).setdefault(iou_key, {})
                by_sample[sample] = entry
    return out


def build_statements(
    several_per_class: Records, ap_one: dict[str, dict[str, float]]
) -> dict[str, object]:
    """Return the classes where composition is above the union, and the union share.

    Both are taken on the test sample at IoU 0.30: the first on the images with several
    instances, the second on those with one.
    """
    iou_key = format_iou_key(IOU)
    ap_several = {
        domain: bootstrap.compute_ap_table(images, (COMPOSE, UNION), ious=REPORTED_IOUS)
        for domain, images in several_per_class.items()
    }
    return {
        "above_union": sorted(
            domain
            for domain, ap in ap_several.items()
            if ap[COMPOSE][iou_key] - ap[UNION][iou_key] > 0
        ),
        "union_share": ap_one[UNION][iou_key] / ap_one[UPPER][iou_key],
    }


def compute() -> Json:
    per_class = build_class_records("test")
    several_per_class = {domain: select_several(images) for domain, images in per_class.items()}
    test_images = [image for class_images in per_class.values() for image in class_images]
    test = {
        "all": test_images,
        "one": [image for image in test_images if len(image["gt"]) == 1],
        "several": select_several(test_images),
    }
    replication_images = [
        image
        for class_images in build_class_records("replication").values()
        for image in class_images
    ]
    replication = {"all": replication_images, "several": select_several(replication_images)}
    ap = {
        subset: bootstrap.compute_ap_table(test[subset], arms, ious=ious)
        for subset, arms, ious in AP_TABLES
    }
    return {
        "samples": {
            "test": {
                "n_img": {subset: len(images) for subset, images in test.items()},
                "ap": ap,
                "by_class": {
                    domain: {
                        "all": {"n_img": len(per_class[domain])},
                        "several": {"n_img": len(several_per_class[domain])},
                    }
                    for domain in per_class
                },
            },
            "replication": {
                "n_img": {subset: len(images) for subset, images in replication.items()}
            },
        },
        "contrasts": build_contrast_section({"test": test, "replication": replication}),
        "statements": build_statements(several_per_class, ap["one"]),
    }
