"""CLIP embeddings of cropped detections."""

from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from PIL.Image import Image
from transformers import CLIPModel, CLIPProcessor

from src.common.geometry import Box, LabelledBox

CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"
# what load_embedder returns: one row per crop
Embedder = Callable[[list[Image]], NDArray[np.float16]]


def keep_top_k_per_class(detections: Sequence[LabelledBox], topk: int) -> list[LabelledBox]:
    by_class: dict[str, list[LabelledBox]] = {}
    for detection in detections:
        by_class.setdefault(detection[0], []).append(detection)
    out: list[LabelledBox] = []
    for class_detections in by_class.values():
        out.extend(
            sorted(class_detections, key=lambda candidate: candidate[1], reverse=True)[:topk]
        )
    return out


def crop(image: Image, box: Box) -> Image | None:
    """Return the padded crop of a box, or None when it is under four pixels."""
    width, height = image.size
    x1, y1, x2, y2 = box
    box_width, box_height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1 = int(max(0, x1 - 0.06 * box_width))
    y1 = int(max(0, y1 - 0.06 * box_height))
    x2 = int(min(width, x2 + 0.06 * box_width))
    y2 = int(min(height, y2 + 0.06 * box_height))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return image.crop((x1, y1, x2, y2))


def load_embedder(device: str) -> Embedder:
    model = CLIPModel.from_pretrained(CLIP_CHECKPOINT).eval().to(device)
    processor = CLIPProcessor.from_pretrained(CLIP_CHECKPOINT)

    def embed(crops: list[Image]) -> NDArray[np.float16]:
        if not crops:
            return np.zeros((0, model.config.projection_dim), np.float16)
        inputs = processor(images=crops, return_tensors="pt").to(device)
        with torch.no_grad():
            vision = model.vision_model(pixel_values=inputs["pixel_values"])
            features = model.visual_projection(vision.pooler_output)
        features = torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().numpy().astype(np.float16)

    return embed
