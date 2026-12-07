"""Reader of the ontology O and of the dataset ontology it imports (Section 4)."""

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TypedDict

from owlready2 import (
    EXACTLY,
    MAX,
    MIN,
    SOME,
    VALUE,
    And,
    Ontology,
    Restriction,
    Thing,
    ThingClass,
    World,
)

from src.common import paths
from src.common.dataset import Domain

ONTOLOGY_IRI = "http://www.semanticweb.org/halushka/ontologies/2026/11/structuralObjects"
DATASET_ONTOLOGY_IRI = "http://www.semanticweb.org/donadello/ontologies/2015/11/pascalPartOntology"
# the dataset ships a second file with the same IRI and no cardinalities; the seed and
# required types of Algorithm 1 need the cardinalities, hence the pin on the content
DATASET_ONTOLOGY_SHA256 = "2daa29c91ccf0e5de521bfe44ce9ba92a56795ebbe8df3ceee1430d23fbbddbd"

# a layout interval as LAYOUT_INTERVALS holds it: (start, end) in fractions of the whole's height
Band = tuple[float, float]
# the interval of a part type that O gives none: the whole height of the whole
NO_INTERVAL: Band = (0.0, 1.0)
# how many parts of a type a whole has: (lower, upper), upper None when unbounded
CountBound = tuple[int, int | None]
# a part-in-whole class of O, the class of its whole, the part class of the dataset
PartClass = tuple[ThingClass, ThingClass, ThingClass]


@dataclass(frozen=True)
class Template:
    name: str
    generic_word: str  # names the whole while the species is withheld
    parts: frozenset[str]  # prompt words of the part types
    bands: dict[str, Band]  # layout intervals, shaped as in LAYOUT_INTERVALS
    seed_types: frozenset[str]
    required_types: frozenset[str]
    species: frozenset[str]  # class keys below the template


class Knowledge(TypedDict):
    dataset_ontology: Ontology  # the dataset ontology
    ontology: Ontology  # O
    parts: list[PartClass]
    wholes: dict[str, ThingClass]  # the class of the whole of each class key
    DOMAINS: dict[str, Domain]
    LAYOUT_INTERVALS: dict[str, dict[str, Band]]


# served by the module __getattr__ below
DOMAINS: dict[str, Domain]
LAYOUT_INTERVALS: dict[str, dict[str, Band]]


def open_ontologies(ontology_path: Path | None = None) -> tuple[World, Ontology, Ontology]:
    """Open both ontologies in a separate World and return (world, dataset ontology, O)."""
    if not paths.DATASET_ONTOLOGY.exists():
        raise FileNotFoundError(f"{paths.DATASET_ONTOLOGY} is missing; run: python -m src fetch")
    with paths.DATASET_ONTOLOGY.open("rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != DATASET_ONTOLOGY_SHA256:
        raise ValueError(f"{paths.DATASET_ONTOLOGY} is not the pinned file: its SHA-256 differs")
    world = World()
    dataset_ontology = world.get_ontology(DATASET_ONTOLOGY_IRI).load(fileobj=io.BytesIO(data))
    source = ontology_path or paths.ONTOLOGY
    with source.open("rb") as f:
        ontology = world.get_ontology(ONTOLOGY_IRI).load(fileobj=f)
    return world, dataset_ontology, ontology


def _read_part_classes(ontology: Ontology) -> list[PartClass]:
    """Return (class, whole, dataset part class) of each class of O defined as a Part of a whole."""
    out: list[PartClass] = []
    for owl_class in ontology.classes():
        if not owl_class.equivalent_to:
            continue
        operands = (
            owl_class.equivalent_to[0].Classes
            if isinstance(owl_class.equivalent_to[0], And)
            else []
        )
        named = [operand for operand in operands if isinstance(operand, ThingClass)]
        restrictions = [operand for operand in operands if isinstance(operand, Restriction)]
        out.append((owl_class, restrictions[0].value, named[0]))
    return out


def read_prompt_word(ontology: Ontology, owl_class: ThingClass) -> str:
    words = ontology.promptWord[owl_class]
    if len(words) != 1:
        raise ValueError(f"{owl_class.name}: one promptWord expected, found {list(words)}")
    return str(words[0])


def read_layout_interval(ontology: Ontology, owl_class: ThingClass) -> tuple[float, float] | None:
    """Return (start, end) of a part-in-whole class from its hasValue axioms, None without them."""
    found: dict[object, float] = {}
    for restriction in owl_class.is_a:
        if (
            isinstance(restriction, Restriction)
            and restriction.type == VALUE
            and restriction.property in (ontology.layoutIntervalStart, ontology.layoutIntervalEnd)
        ):
            if restriction.property in found:
                raise ValueError(f"{owl_class.name}: {restriction.property.name} is stated twice")
            found[restriction.property] = restriction.value
    if not found:
        return None
    return float(found[ontology.layoutIntervalStart]), float(found[ontology.layoutIntervalEnd])


def read_part_count_bounds(
    dataset_ontology: Ontology, whole_class: ThingClass
) -> dict[ThingClass, CountBound]:
    """Return {part class: (lower, upper)} from the hasParts restrictions of ``whole_class``.

    Those of its ancestors count too. The upper bound is None when unbounded.
    """
    out: dict[ThingClass, CountBound] = {}
    for ancestor in whole_class.ancestors():
        for restriction in ancestor.is_a:
            if not (
                isinstance(restriction, Restriction)
                and restriction.property is dataset_ontology.hasParts
            ):
                continue
            lo, hi = out.get(restriction.value, (0, None))
            if restriction.type == SOME:
                lo = max(lo, 1)
            elif restriction.type in (EXACTLY, MIN, MAX):
                if restriction.type != MAX:
                    lo = max(lo, restriction.cardinality)
                if restriction.type != MIN:
                    hi = restriction.cardinality if hi is None else min(hi, restriction.cardinality)
            else:
                raise ValueError(f"{ancestor.name}: hasParts restriction of an unsupported kind")
            out[restriction.value] = (lo, hi)
    return out


def _read_generic_word(ontology: Ontology, owl_class: ThingClass) -> str:
    """Prompt word of the nearest class at or above ``owl_class`` that has one."""
    level = [owl_class]
    while level:
        words = sorted(
            {str(word) for level_class in level for word in ontology.promptWord[level_class]}
        )
        if len(words) == 1:
            return words[0]
        if words:
            raise ValueError(f"{owl_class.name}: more than one generic prompt word: {words}")
        level = [
            parent
            for level_class in level
            for parent in level_class.is_a
            if isinstance(parent, ThingClass) and parent is not Thing
        ]
    raise ValueError(f"{owl_class.name}: no class above it has a prompt word")


def read_knowledge(world: World, dataset_ontology: Ontology, ontology: Ontology) -> Knowledge:
    parts = _read_part_classes(ontology)
    part_in_whole_classes = {part_in_whole for part_in_whole, _whole, _dataset_part in parts}
    wholes: dict[str, ThingClass] = {}
    domains: dict[str, Domain] = {}
    layout_intervals: dict[str, dict[str, Band]] = {}
    for owl_class in world.classes():
        if owl_class in part_in_whole_classes or not ontology.promptWord[owl_class]:
            continue
        own = [
            (part_in_whole, dataset_part)
            for part_in_whole, whole, dataset_part in parts
            if whole in owl_class.ancestors()
        ]
        if not own:
            continue  # a word without parts is a generic name, e.g. "animal"
        key = read_prompt_word(ontology, owl_class)
        bounds = read_part_count_bounds(dataset_ontology, owl_class)
        part_map: dict[str, str] = {}
        bands: dict[str, Band] = {}
        for part_in_whole, dataset_part in own:
            word = read_prompt_word(ontology, part_in_whole)
            if bounds.get(dataset_part, (0, None))[0] < 1:
                raise ValueError(
                    f"{part_in_whole.name}: no hasParts axiom of the dataset ontology "
                    f"gives {owl_class.name} a {dataset_part.name}"
                )
            if dataset_part.name in part_map or word in part_map.values():
                raise ValueError(
                    f"{owl_class.name}: part {dataset_part.name} or word {word} occurs twice"
                )
            part_map[dataset_part.name] = word
            interval = read_layout_interval(ontology, part_in_whole)
            if interval is not None:
                bands[word] = interval
        if key in domains:
            raise ValueError(f"prompt word {key} names two classes")
        wholes[key] = owl_class
        domains[key] = Domain(key, dict(sorted(part_map.items())))
        layout_intervals[key] = bands
    return {
        "dataset_ontology": dataset_ontology,
        "ontology": ontology,
        "parts": parts,
        "wholes": wholes,
        "DOMAINS": dict(sorted(domains.items())),
        "LAYOUT_INTERVALS": dict(sorted(layout_intervals.items())),
    }


@cache
def load_knowledge_base() -> Knowledge:
    return read_knowledge(*open_ontologies())


def __getattr__(name: str) -> object:
    # DOMAINS and LAYOUT_INTERVALS are read from the files on first use, so that
    # python -m src fetch can run before they exist
    if name in ("DOMAINS", "LAYOUT_INTERVALS"):
        # a TypedDict takes only literal keys; read as a mapping it takes the name
        knowledge: Mapping[str, object] = load_knowledge_base()
        return knowledge[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_template(name: str) -> Template:
    """Return what Algorithm 1 takes from O for a class with its species withheld.

    A seed type has exactly one part per whole, a required type at least one part and no upper
    bound. O does not fix this choice; the rule is a parameter of Algorithm 1.
    """
    knowledge = load_knowledge_base()
    dataset_ontology, ontology = knowledge["dataset_ontology"], knowledge["ontology"]
    template_class = ontology[name]
    if template_class is None:
        raise KeyError(name)
    own = [
        (part_in_whole, dataset_part)
        for part_in_whole, whole, dataset_part in knowledge["parts"]
        if whole in template_class.ancestors()
    ]
    words = {
        dataset_part: read_prompt_word(ontology, part_in_whole)
        for part_in_whole, dataset_part in own
    }
    bounds = read_part_count_bounds(dataset_ontology, template_class)
    bands: dict[str, Band] = {}
    for part_in_whole, dataset_part in own:
        interval = read_layout_interval(ontology, part_in_whole)
        if interval is not None:
            bands[words[dataset_part]] = interval
    return Template(
        name=name,
        generic_word=_read_generic_word(ontology, template_class),
        parts=frozenset(words.values()),
        bands=bands,
        seed_types=frozenset(
            word for dataset_part, word in words.items() if bounds.get(dataset_part) == (1, 1)
        ),
        required_types=frozenset(
            word
            for dataset_part, word in words.items()
            if dataset_part in bounds
            and bounds[dataset_part][0] >= 1
            and bounds[dataset_part][1] is None
        ),
        species=frozenset(
            key
            for key, whole_class in knowledge["wholes"].items()
            if template_class in whole_class.ancestors()
        ),
    )
