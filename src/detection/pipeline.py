"""The records of the detections and CLIP embeddings of one image, as stored in data/detections."""

import torch
from PIL import Image

from src.common.dataset import Domain, EmbeddingRecord, MultiInstanceRecord, SingleInstanceRecord
from src.common.geometry import Box, LabelledBox, suppress_per_class, suppress_scored_boxes
from src.detection.detectors import Detections
from src.detection.embeddings import Embedder, crop, keep_top_k_per_class

# the NMS of the whole detections: looser than the default, so that overlapping
# instances survive
MULTI_INSTANCE_WHOLE_IOU = 0.65
WHOLE_TOPK = 12


def choose_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_part_prompts(domain: Domain) -> list[str]:
    return [domain.name] + [
        f"{domain.name} {part}" for part in sorted(set(domain.part_map.values()))
    ]


def build_single_instance_record(
    image: Image.Image, detections: Detections
) -> SingleInstanceRecord:
    wholes, parts = detections
    width, height = image.size
    whole_box: Box = max(wholes, key=lambda whole: whole[0])[1] if wholes else [0, 0, width, height]
    return {
        "W": width,
        "H": height,
        "whole_box": whole_box,
        "parts_det": suppress_per_class(parts),
        "gt_parts": [],
    }


def build_embedding_record(
    image: Image.Image, record: SingleInstanceRecord, embed: Embedder, topk: int
) -> EmbeddingRecord:
    crops: list[Image.Image] = []
    kept: list[LabelledBox] = []
    for detection in keep_top_k_per_class(record["parts_det"], topk):
        part_crop = crop(image, detection[2])
        if part_crop is not None:
            crops.append(part_crop)
            kept.append(detection)
    crops.append(crop(image, record["whole_box"]) or image)
    embeddings = embed(crops)
    return {"sel": kept, "pe": embeddings[:-1], "we": embeddings[-1]}


def build_multi_instance_record(
    image: Image.Image, detections: Detections, embed: Embedder
) -> MultiInstanceRecord:
    wholes, parts = detections
    parts = suppress_per_class(parts)
    wholes = suppress_scored_boxes(wholes, iou_threshold=MULTI_INSTANCE_WHOLE_IOU, topk=WHOLE_TOPK)
    return {
        "W": image.size[0],
        "H": image.size[1],
        "part_dets": parts,
        "part_emb": embed([crop(image, part[2]) or image for part in parts]),
        "gts": [],
        "whole_dets": wholes,
        "whole_det_emb": embed([crop(image, box) or image for _score, box in wholes]),
    }
