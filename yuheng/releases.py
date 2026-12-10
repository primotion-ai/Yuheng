"""Immutable weight releases and their expected files."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    subdir: str
    filenames: tuple[str, ...]


RELEASES = {
    "4b": Release(
        "primotion-ai/Yuheng",
        "dfe28d0b65834b9f1b8b4b79825402083603f04d",
        "Yuheng-4B",
        ("model.safetensors",),
    ),
    "27b": Release(
        "primotion-ai/Yuheng",
        "dfe28d0b65834b9f1b8b4b79825402083603f04d",
        "Yuheng-27B",
        tuple(f"model-{i:05d}-of-00022.safetensors" for i in range(1, 23)),
    ),
}
