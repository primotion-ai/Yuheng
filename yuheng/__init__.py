"""Public interface for reference-conditioned progress prediction (protocols v1 and v2_1)."""
__all__ = [
    "PROTOCOLS",
    "SequencePrediction",
    "Yuheng",
    "YuhengSession",
    "uniform_history_indices",
]


def __getattr__(name):
    if name in ("Yuheng", "YuhengSession"):
        from . import inference

        return getattr(inference, name)
    if name in ("SequencePrediction", "uniform_history_indices"):
        from . import protocol_v2_1

        return getattr(protocol_v2_1, name)
    if name == "PROTOCOLS":
        from .releases import PROTOCOLS

        return PROTOCOLS
    raise AttributeError(name)
