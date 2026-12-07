"""Put the dataset ontology and the data archive in place: ``python -m src fetch``."""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

from src.common import paths
from src.method import ontology

DATASET_ONTOLOGY_COMMIT = "bb99a9dc875bcadd37b29a9fe581a6c442cfb31b"
DATASET_ONTOLOGY_URL = (
    f"https://raw.githubusercontent.com/ivanDonadello/semantic-PASCAL-Part/{DATASET_ONTOLOGY_COMMIT}/"
    f"ontology/{paths.DATASET_ONTOLOGY.name}"
)
DATA_URL = "https://github.com/oleksandr-halushka/sor/releases/download/v1.0.0/data.zip"
DATA_SHA256 = "f5958a7236a14b357e77b7a6333fc7178b979e2e1bd5a4fefaa10938897488a6"
CHECKSUMS = paths.DATA / "SHA256SUMS"


def is_data_in_place() -> bool:
    if not CHECKSUMS.exists():
        return False
    for line in CHECKSUMS.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        path = paths.DATA / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return False
    return True


def read_archive(local_copy: Path | None) -> bytes:
    if local_copy is not None:
        return local_copy.read_bytes()
    with urllib.request.urlopen(DATA_URL, timeout=600) as response:
        return bytes(response.read())


def fetch_ontology() -> bool:
    if (
        paths.DATASET_ONTOLOGY.exists()
        and hashlib.sha256(paths.DATASET_ONTOLOGY.read_bytes()).hexdigest()
        == ontology.DATASET_ONTOLOGY_SHA256
    ):
        print(f"{paths.DATASET_ONTOLOGY}: in place")
        return True
    with urllib.request.urlopen(DATASET_ONTOLOGY_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != ontology.DATASET_ONTOLOGY_SHA256:
        print(f"{DATASET_ONTOLOGY_URL}: SHA-256 differs from the pin, nothing written")
        return False
    paths.DATASET_ONTOLOGY.parent.mkdir(parents=True, exist_ok=True)
    with paths.DATASET_ONTOLOGY.open("wb") as f:
        f.write(data)
    print(f"{paths.DATASET_ONTOLOGY}: fetched, SHA-256 matches the pin")
    return True


def fetch_archive(local_copy: Path | None) -> bool:
    if is_data_in_place():
        print(f"{paths.DATA}: in place")
        return True
    archive_bytes = read_archive(local_copy)
    if hashlib.sha256(archive_bytes).hexdigest() != DATA_SHA256:
        print(f"{local_copy or DATA_URL}: SHA-256 differs from the pin, nothing extracted")
        return False
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        archive.extractall(paths.DATA)
    if not is_data_in_place():
        print(f"{paths.DATA}: extracted files differ from SHA256SUMS")
        return False
    print(f"{paths.DATA}: extracted, SHA256SUMS verified")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch the dataset ontology and the data archive.")
    parser.add_argument("--archive", type=Path, help="local copy of data.zip")
    arguments = parser.parse_args()
    ontology_ready = fetch_ontology()
    data_ready = fetch_archive(arguments.archive)
    return 0 if ontology_ready and data_ready else 1
