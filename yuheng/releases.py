"""Immutable weight releases and their expected files."""
from dataclasses import dataclass

PROTOCOLS = ("v1", "v2_1")


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    subdir: str
    filenames: tuple[str, ...]
    protocol: str
    assets_dir: str


RELEASES = {
    "4b": Release(
        "primotion-ai/Yuheng",
        "05861ff8a84f8005cf9e3ed88df7337601a811fd",
        "Yuheng-4B",
        ("model.safetensors",),
        protocol="v1",
        assets_dir="4b",
    ),
    "27b": Release(
        "primotion-ai/Yuheng",
        "05861ff8a84f8005cf9e3ed88df7337601a811fd",
        "Yuheng-27B",
        tuple(f"model-{i:05d}-of-00022.safetensors" for i in range(1, 23)),
        protocol="v1",
        assets_dir="27b",
    ),
    "800m": Release(
        "primotion-ai/Yuheng",
        "05861ff8a84f8005cf9e3ed88df7337601a811fd",
        "Yuheng2-800M",
        ("model.safetensors",),
        protocol="v2_1",
        assets_dir="800m",
    ),
}

MODEL_ALIASES = {
    "0.8b": "800m",
    "0_8b": "800m",
    "yuheng2-800m": "800m",
    "yuheng2-0.8b": "800m",
}


def resolve_model_key(model: str) -> str:
    key = model.strip().lower()
    key = MODEL_ALIASES.get(key, key)
    if key not in RELEASES:
        valid = ", ".join(repr(k) for k in RELEASES)
        raise ValueError(f"Unsupported model {model!r}; expected one of {valid} (or alias '0.8b')")
    return key
