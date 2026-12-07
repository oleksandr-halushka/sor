"""Locations of the repository directories and the files the code reads."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data"
GROUPING_MODELS = MODELS / "grouping.json"
RESULTS_LABELS = ROOT / "results_labels.json"
ONTOLOGY = ROOT / "src" / "method" / "structural-objects.owl"
ONTOLOGY_WITHOUT_INTERVALS = DATA / "ontology" / "structural-objects-no-intervals.owl"
DATASET_ONTOLOGY = DATA / "ontology" / "semanticPASCALPartCardinalityAxioms.owl"
RESCORER_VARIANTS = DATA / "scores" / "rescorer_variants.npz"
RESCORING_REFERENCE = DATA / "scores" / "rescorer_seed42.pkl"
RESCORER_SEED_AP = DATA / "scores" / "rescorer_seed_ap.json"


def get_single_instance_path(domain: str) -> Path:
    return DATA / "detections" / "single" / f"{domain}.pkl"


def get_embedding_path(domain: str) -> Path:
    return DATA / "detections" / "single_clip" / f"{domain}.pkl"


def get_multi_instance_path(domain: str, detector: str = "owlv2") -> Path:
    return DATA / "detections" / "multi" / detector / f"{domain}.pkl"


def get_composition_path(domain: str, split: str = "test") -> Path:
    return DATA / "detections" / "composition" / split / f"{domain}.pkl"
