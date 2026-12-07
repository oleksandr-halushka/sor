"""The classes of the dataset and the shape of the stored detection records."""

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from src.common.geometry import Box, LabelledBox, ScoredBox

DOMAIN_NAMES: list[str] = ["cat", "dog", "car", "bicycle", "horse", "cow", "sheep", "aeroplane"]


class Instance(TypedDict):
    whole_box: Box
    # (prompt, box): a part is named by its prompt
    parts: list[tuple[str, Box]]


@dataclass(frozen=True)
class Domain:
    """A class of the dataset: its key, which is also its prompt word, and its part prompt words."""

    name: str  # class key and prompt word of the whole, e.g. "dog"; the key of LAYOUT_INTERVALS
    part_map: dict[str, str]  # part class of the dataset -> prompt word of the part


class SingleInstanceRecord(TypedDict):
    W: int
    H: int
    # best detection of the species prompt, else the whole image
    whole_box: Box
    parts_det: list[LabelledBox]  # after non-maximum suppression per prompt
    gt_parts: list[tuple[str, list[float]]]  # the annotated parts, named by prompt


# the cache of single-instance images of a class, keyed by (split, file name)
SingleInstanceCache = dict[tuple[str, str], SingleInstanceRecord]


class MultiInstanceRecord(TypedDict):
    W: int
    H: int
    part_dets: list[LabelledBox]  # after non-maximum suppression per prompt
    part_emb: NDArray[np.float16]  # one row per part detection
    gts: list[Instance]  # their parts named by the prompts
    whole_dets: list[ScoredBox]  # the species prompt, after suppression
    whole_det_emb: NDArray[np.float16]  # one row per detected whole


# the cache of multi-instance images of a class, keyed by (split, file name)
MultiInstanceCache = dict[tuple[str, str], MultiInstanceRecord]


class EmbeddingRecord(TypedDict):
    """The CLIP embeddings of one image, float16 and of unit length."""

    # the embedded part detections, the top k per prompt
    sel: list[LabelledBox]
    pe: NDArray[np.float16]  # one row per detection of sel
    we: NDArray[np.float16]  # the crop of the detected whole


# the CLIP embeddings of a class and detector, keyed by (split, file name)
EmbeddingCache = dict[tuple[str, str], EmbeddingRecord]


def extract_part_name(label: str) -> str:
    """Return the part word of a prompt: the prompt without the word of its whole."""
    return label.split(" ", 1)[1]
