"""The frozen open-vocabulary detector OWLv2 on one image."""

from collections.abc import Callable

import torch
from PIL.Image import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from src.common.geometry import LabelledBox, ScoredBox

OWLV2_CHECKPOINT = "google/owlv2-base-patch16-ensemble"

# what a detector returns for one image: the wholes and the parts
Detections = tuple[list[ScoredBox], list[LabelledBox]]


def detect_owlv2(
    processor: Owlv2Processor,
    model: Owlv2ForObjectDetection,
    image: Image,
    prompts: list[str],
    device: str,
) -> Detections:
    """Return the detections of ``prompts[0]`` as the wholes and the others as the parts."""
    inputs = processor(text=[prompts], images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    width, height = image.size
    result = processor.post_process_grounded_object_detection(
        outputs, target_sizes=torch.tensor([[height, width]], device=device), threshold=0.01
    )[0]
    labels = result["labels"]
    wholes: list[ScoredBox] = []
    parts: list[LabelledBox] = []
    for box, score, label in zip(result["boxes"], result["scores"], labels, strict=False):
        label_index = int(label)
        coordinates = box.tolist()
        if label_index == 0:
            wholes.append((float(score), coordinates))
        else:
            parts.append((prompts[label_index], float(score), coordinates))
    return wholes, parts


def load_detector(device: str) -> Callable[[Image, list[str]], Detections]:
    owl_processor = Owlv2Processor.from_pretrained(OWLV2_CHECKPOINT)
    owl_model = Owlv2ForObjectDetection.from_pretrained(OWLV2_CHECKPOINT).eval().to(device)
    return lambda image, prompts: detect_owlv2(owl_processor, owl_model, image, prompts, device)
