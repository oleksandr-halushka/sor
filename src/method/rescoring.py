"""Re-scorer of part detections, a message-passing network over per-image graphs (Section 4.1)."""

import math
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from src.common.dataset import (
    Domain,
    EmbeddingCache,
    EmbeddingRecord,
    SingleInstanceCache,
    SingleInstanceRecord,
    extract_part_name,
)
from src.common.geometry import Box, LabelledBox, compute_area, compute_ioa, expand_box
from src.evaluation.metrics import ImageRecord
from src.method.ontology import DOMAINS, LAYOUT_INTERVALS, NO_INTERVAL, Band

GEOMETRIC_FEATURES = (
    "share_in_whole_expanded_10",
    "share_in_whole_expanded_25",
    "size_fraction",
    "log_size_fraction",
    "centre_x",
    "centre_y",
    "distance_from_interval",
    "inside_interval",
    "log_aspect_ratio",
    "prompts_detected",
    "confidence_rank",
)
GEOMETRIC_FEATURE_COUNT = len(GEOMETRIC_FEATURES)
EMBEDDING_SIZE = 512
PART_WORDS = sorted({role for domain in DOMAINS.values() for role in domain.part_map.values()})
PART_WORD_INDEX = {role: i for i, role in enumerate(PART_WORDS)}
NODE_FEATURE_COUNT = EMBEDDING_SIZE + GEOMETRIC_FEATURE_COUNT + len(PART_WORDS)

# a node of an image graph: (prompt, confidence, box) of the embedded detection
NodeKey = tuple[str, float, tuple[float, ...]]


class ImageNodes(TypedDict):
    dets: list[LabelledBox]  # every cached part detection
    gt: list[tuple[str, list[float]]]
    X: NDArray[np.float32]  # one row per embedded detection, NODE_FEATURE_COUNT columns
    node_key: list[NodeKey]  # the detection of each row of X
    we: NDArray[np.float32]  # the detected whole


class BatchTensors(TypedDict):
    X: torch.Tensor  # node features of all images, stacked
    img_id: torch.Tensor  # the image of each node
    WE: torch.Tensor  # the embedding of the detected whole of each image
    M: int


def _compute_features(
    box: Box,
    record: SingleInstanceRecord,
    band: Sequence[float],
    n_prompts_detected: int,
    confidence_rank: float,
) -> list[float]:
    whole_box = record["whole_box"]
    whole_expanded_10 = expand_box(whole_box, 0.10, record["W"], record["H"])
    whole_expanded_25 = expand_box(whole_box, 0.25, record["W"], record["H"])
    whole_width = max(1.0, whole_box[2] - whole_box[0])
    whole_height = max(1.0, whole_box[3] - whole_box[1])
    size_fraction = min(compute_area(box) / compute_area(whole_box), 3.0)
    centre_x = ((box[0] + box[2]) / 2.0 - whole_box[0]) / whole_width
    centre_y = ((box[1] + box[3]) / 2.0 - whole_box[1]) / whole_height
    lo, hi = band[0], band[1]
    if lo <= centre_y <= hi:
        deviation, in_band = 0.0, 1.0
    else:
        deviation, in_band = (lo - centre_y if centre_y < lo else centre_y - hi), 0.0
    box_width, box_height = box[2] - box[0], box[3] - box[1]
    return [
        compute_ioa(box, whole_expanded_10),
        compute_ioa(box, whole_expanded_25),
        size_fraction,
        math.log(size_fraction + 1e-3),
        centre_x,
        centre_y,
        deviation,
        in_band,
        math.log((box_width + 1.0) / (box_height + 1.0)),
        float(n_prompts_detected),
        confidence_rank,
    ]


def _rank_confidences(detections: Sequence[LabelledBox]) -> tuple[dict[int, float], int]:
    """Rank each detection among those of its prompt, 0 (best) to 1, and count the prompts."""
    index_by_prompt: dict[str, list[int]] = {}
    for i, (label, _confidence, _box) in enumerate(detections):
        index_by_prompt.setdefault(label, []).append(i)
    rank: dict[int, float] = {}
    for indices in index_by_prompt.values():
        order = sorted(indices, key=lambda j: detections[j][1], reverse=True)
        for position, j in enumerate(order):
            rank[j] = position / (len(order) - 1) if len(order) > 1 else 0.0
    return rank, len(index_by_prompt)


def _build_node_features(
    record: SingleInstanceRecord, embedding_record: EmbeddingRecord, bands: Mapping[str, Band]
) -> tuple[NDArray[np.float32], list[NodeKey]]:
    detections = record["parts_det"]
    rank, n_prompts_detected = _rank_confidences(detections)
    position = {
        (label, round(confidence, 6), tuple(box)): j
        for j, (label, confidence, box) in enumerate(detections)
    }
    selected_detections, part_embeddings = embedding_record["sel"], embedding_record["pe"]
    features = np.zeros((len(selected_detections), NODE_FEATURE_COUNT), np.float32)
    node_key: list[NodeKey] = []
    for i, (label, confidence, box) in enumerate(selected_detections):
        part = extract_part_name(label)
        j = position.get((label, round(confidence, 6), tuple(box)), -1)
        band = bands.get(part, NO_INTERVAL)
        features[i, :EMBEDDING_SIZE] = part_embeddings[i].astype(np.float32)
        features[i, EMBEDDING_SIZE : EMBEDDING_SIZE + GEOMETRIC_FEATURE_COUNT] = _compute_features(
            box, record, band, n_prompts_detected, rank.get(j, 0.0)
        )
        if part in PART_WORD_INDEX:
            features[i, EMBEDDING_SIZE + GEOMETRIC_FEATURE_COUNT + PART_WORD_INDEX[part]] = 1.0
        node_key.append((label, confidence, tuple(box)))
    return features, node_key


def build_image_records(
    store: SingleInstanceCache,
    embeddings: EmbeddingCache,
    domain: Domain,
    split: str,
    *,
    layout_intervals: Mapping[str, Mapping[str, Band]] = LAYOUT_INTERVALS,
) -> list[ImageNodes]:
    bands = layout_intervals.get(domain.name, {})
    records: list[ImageNodes] = []
    for (image_split, file_name), record in store.items():
        if image_split != split:
            continue
        embedding_record = embeddings[(image_split, file_name)]
        features, node_key = _build_node_features(record, embedding_record, bands)
        records.append(
            {
                "dets": list(record["parts_det"]),
                "gt": record["gt_parts"],
                "X": features,
                "node_key": node_key,
                "we": embedding_record["we"].astype(np.float32),
            }
        )
    return records


def _compute_image_mean(
    hidden: torch.Tensor, image_ids: torch.Tensor, n_images: int
) -> torch.Tensor:
    """Return the mean node row of each image, zero for an image without nodes."""
    sums = torch.zeros(n_images, hidden.shape[1], device=hidden.device).index_add_(
        0, image_ids, hidden
    )
    counts = torch.zeros(n_images, device=hidden.device).index_add_(
        0, image_ids, torch.ones(len(hidden), device=hidden.device)
    )
    return sums / counts.clamp_min(1.0).unsqueeze(1)


class RescoringNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_bn = nn.BatchNorm1d(NODE_FEATURE_COUNT)
        self.lin1 = nn.Linear(NODE_FEATURE_COUNT, 128)
        self.ctx1 = nn.Linear(NODE_FEATURE_COUNT + EMBEDDING_SIZE, 128)
        self.lin2 = nn.Linear(128, 64)
        self.ctx2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)

    def forward(self, batch: BatchTensors) -> torch.Tensor:
        """Return the logit of a true part for every node (Equation 7).

        Every image reads its own context.
        """
        image_ids, n_images = batch["img_id"], batch["M"]
        normalised = self.in_bn(batch["X"])
        input_image_mean = _compute_image_mean(normalised, image_ids, n_images)
        context = torch.cat([input_image_mean[image_ids], batch["WE"][image_ids]], dim=1)
        hidden1 = self.lin1(normalised) + self.ctx1(context)
        hidden1 = self.drop(self.act(hidden1))
        hidden2 = self.lin2(hidden1) + self.ctx2(
            _compute_image_mean(hidden1, image_ids, n_images)[image_ids]
        )
        logits: torch.Tensor = self.out(self.act(hidden2))
        return logits.squeeze(-1)


def build_arms_from_probabilities(
    records: Sequence[ImageNodes], probabilities_by_mode: Mapping[str, NDArray[np.float32]]
) -> list[ImageRecord]:
    """Return per image the ``raw`` arm and one arm per mode, the confidence times the probability.

    This is Equation 6; a detection without a node keeps its confidence.
    """
    out: list[ImageRecord] = []
    # the nodes of all images are numbered as convert_to_tensors does: records, then node_key
    node_offset = 0
    for record in records:
        key_to_index = {key: node_offset + i for i, key in enumerate(record["node_key"])}
        node_offset += len(record["node_key"])
        systems: dict[str, list[LabelledBox]] = {arm: [] for arm in ["raw", *probabilities_by_mode]}
        for label, confidence, box in record["dets"]:
            node_key = (label, confidence, tuple(box))
            systems["raw"].append((label, confidence, box))
            for mode, probabilities in probabilities_by_mode.items():
                score = (
                    confidence * float(probabilities[key_to_index[node_key]])
                    if node_key in key_to_index
                    else confidence
                )
                systems[mode].append((label, score, box))
        out.append({"sys": systems, "gt": record["gt"]})
    return out


def convert_to_tensors(records: Sequence[ImageNodes], device: str) -> BatchTensors:
    feature_rows: list[NDArray[np.float32]]
    image_ids: list[int]
    whole_embeddings: list[NDArray[np.float32]]
    feature_rows, image_ids, whole_embeddings = [], [], []
    for image_index, record in enumerate(records):
        whole_embeddings.append(record["we"])
        for i in range(len(record["node_key"])):
            feature_rows.append(record["X"][i])
            image_ids.append(image_index)
    return {
        "X": torch.tensor(np.vstack(feature_rows)).to(device),
        "img_id": torch.tensor(np.array(image_ids, np.int64)).to(device),
        "WE": torch.tensor(np.vstack(whole_embeddings)).to(device),
        "M": len(records),
    }


def predict(net: RescoringNet, batch: BatchTensors) -> NDArray[np.float32]:
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(batch)).cpu().numpy()
