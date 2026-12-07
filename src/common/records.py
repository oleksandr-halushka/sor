"""Pickle reading and the JSON document type shared by the experiments."""

import pickle
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)
