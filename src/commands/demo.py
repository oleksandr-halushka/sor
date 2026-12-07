"""Run the three modules on one image: ``python -m src demo <image> <class> [--out <png>]``."""

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from src.common import paths
from src.common.dataset import (
    Domain,
    EmbeddingRecord,
    MultiInstanceRecord,
    SingleInstanceRecord,
    extract_part_name,
)
from src.common.geometry import Box, LabelledBox, suppress_per_class
from src.detection.detectors import Detections, load_detector
from src.detection.embeddings import load_embedder
from src.detection.pipeline import (
    build_embedding_record,
    build_multi_instance_record,
    build_part_prompts,
    build_single_instance_record,
    choose_device,
)
from src.method import composition
from src.method.grouping import build_scene, load_grouping_models, pick_learned
from src.method.ontology import DOMAINS, LAYOUT_INTERVALS
from src.method.rescoring import (
    RescoringNet,
    build_arms_from_probabilities,
    build_image_records,
    convert_to_tensors,
    predict,
)

EMBEDDED_PER_PROMPT = 12
PARTS_SHOWN = 8
COMPOSED_SHOWN = 3
COLOURS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48)]
GREY = (160, 160, 160)

Mark = tuple[Box, tuple[int, int, int], str]
Detector = Callable[[Image.Image, list[str]], Detections]


def format_box(box: Box) -> str:
    return "[" + ", ".join(f"{value:.0f}" for value in box) + "]"


def rescore_parts(
    domain: Domain, single: SingleInstanceRecord, embedding: EmbeddingRecord, device: str
) -> list[LabelledBox]:
    """Return the part detections with the detector score times the probability of a part."""
    key = ("demo", "image")
    records = build_image_records({key: single}, {key: embedding}, domain, "demo")
    batch = convert_to_tensors(records, device)
    net = RescoringNet()
    net.load_state_dict(torch.load(paths.MODELS / "rescorer.pt", weights_only=True))
    net.to(device)
    probabilities = predict(net, batch)
    return list(build_arms_from_probabilities(records, {"gnn": probabilities})[0]["sys"]["gnn"])


def pick_wholes(domain: Domain, record: MultiInstanceRecord) -> list[int | None]:
    """Return per part detection the detected whole the full model picks, or None."""
    model = load_grouping_models("owlv2")["full"]
    scenes = [
        build_scene(record, j, LAYOUT_INTERVALS[domain.name])
        for j in range(len(record["part_dets"]))
    ]
    return [
        pick_learned(scene, "full", model) if len(scene.candidates) else None for scene in scenes
    ]


def compose_wholes(image: Image.Image, detect: Detector) -> list[composition.Hypothesis]:
    generic = composition.QUADRUPED.generic_word
    prompts = [generic] + [f"{generic} {part}" for part in composition.PARTS]
    _wholes, parts = detect(image, prompts)
    named = [
        (extract_part_name(label), score, box) for label, score, box in suppress_per_class(parts)
    ]
    return composition.compose_with_members(named, composition.select_bands(composition.PARTS))


def describe_parts(
    detector_scores: list[float], rescored: list[LabelledBox], shown: list[int]
) -> tuple[list[str], list[Mark]]:
    lines = [f"re-scoring: the {len(shown)} best of {len(rescored)} parts by the new score"]
    marks: list[Mark] = []
    for rank, i in enumerate(shown):
        label, score, box = rescored[i]
        lines.append(
            f"  {extract_part_name(label):<8} detector {detector_scores[i]:.3f}  new {score:.3f}"
            f"  box {format_box(box)}"
        )
        marks.append((box, COLOURS[rank % len(COLOURS)], f"{extract_part_name(label)} {score:.2f}"))
    return lines, marks


def describe_groups(
    record: MultiInstanceRecord,
    rescored: list[LabelledBox],
    picks: list[int | None],
    shown: list[int],
) -> tuple[list[str], list[Mark]]:
    wholes = record["whole_dets"]
    lines = [f"grouping: {len(shown)} best parts, detected wholes: {len(wholes)}"]
    marks: list[Mark] = []
    for whole_index, (score, box) in enumerate(wholes):
        members = [i for i in shown if picks[i] == whole_index]
        if members:
            colour = COLOURS[whole_index % len(COLOURS)]
            names = [extract_part_name(rescored[i][0]) for i in members]
            lines.append(
                f"  whole {whole_index} score {score:.3f} box {format_box(box)}: {', '.join(names)}"
            )
            marks.append((box, colour, f"whole {whole_index} {score:.2f}"))
            marks += [
                (rescored[i][2], colour, name) for i, name in zip(members, names, strict=True)
            ]
    loose = [i for i in shown if picks[i] is None]
    if loose:
        lines.append(
            "  no whole to join: " + ", ".join(extract_part_name(rescored[i][0]) for i in loose)
        )
        marks += [(rescored[i][2], GREY, extract_part_name(rescored[i][0])) for i in loose]
    return lines, marks


def describe_composition(
    composed: list[composition.Hypothesis] | None,
) -> tuple[list[str], list[Mark]]:
    if composed is None:
        return ["composition: covers the animal classes only"], []
    lines = [f"composition: {len(composed)} wholes, up to {COMPOSED_SHOWN} shown"]
    marks: list[Mark] = []
    for rank, (score, box, members) in enumerate(composed[:COMPOSED_SHOWN]):
        counts = Counter(word for word, _score, _box in members)
        names = ", ".join(f"{count} {word}" for word, count in counts.items())
        lines.append(f"  whole score {score:.3f} box {format_box(box)}: {names}")
        marks.append((box, COLOURS[rank % len(COLOURS)], f"{score:.2f}"))
    return lines, marks


def draw_panels(image: Image.Image, panels: list[tuple[str, list[Mark]]]) -> Image.Image:
    width, height = image.size
    canvas = Image.new("RGB", (width * len(panels), height))
    for index, (title, marks) in enumerate(panels):
        panel = image.copy()
        draw = ImageDraw.Draw(panel)
        for (x1, y1, x2, y2), colour, text in marks:
            draw.rectangle((x1, y1, x2, y2), outline=colour, width=2)
            draw.text((x1 + 3, y1 + 3), text, fill=colour, stroke_width=1, stroke_fill="black")
        draw.text((4, 4), title, fill="white", stroke_width=1, stroke_fill="black")
        canvas.paste(panel, (index * width, 0))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the three modules on one image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("domain", choices=sorted(DOMAINS), metavar="class")
    parser.add_argument("--out", type=Path, help="the PNG; default <image>_sor.png")
    arguments = parser.parse_args()
    domain = DOMAINS[arguments.domain]
    image = Image.open(arguments.image).convert("RGB")
    device = choose_device()
    detect = load_detector(device)
    embed = load_embedder(device)
    detections = detect(image, build_part_prompts(domain))
    if not detections[1]:
        raise SystemExit(f"no part of a {domain.name} detected in {arguments.image}")
    single = build_single_instance_record(image, detections)
    embedding = build_embedding_record(image, single, embed, EMBEDDED_PER_PROMPT)
    if not embedding["sel"]:
        raise SystemExit(f"no part of a {domain.name} large enough to embed in {arguments.image}")
    rescored = rescore_parts(domain, single, embedding, device)
    record = build_multi_instance_record(image, detections, embed)
    picks = pick_wholes(domain, record)
    composed = compose_wholes(image, detect) if domain.name in composition.ANIMAL_DOMAINS else None
    # both records suppress the same detections in the same order, so their rows agree
    order = sorted(range(len(rescored)), key=lambda i: rescored[i][1], reverse=True)
    shown = order[:PARTS_SHOWN]
    results = [
        describe_parts([part[1] for part in single["parts_det"]], rescored, shown),
        describe_groups(record, rescored, picks, shown),
        describe_composition(composed),
    ]
    for lines, _marks in results:
        print("\n".join(lines))
    titles = ["re-scoring", "grouping", "composition"]
    panels = [(title, marks) for title, (_lines, marks) in zip(titles, results, strict=True)]
    output_path = arguments.out or arguments.image.with_name(f"{arguments.image.stem}_sor.png")
    draw_panels(image, panels).save(output_path)
    print(f"wrote {output_path}")
