"""Protocol v2_1 multi-frame prompt formatting, uniform history sampling, and text output parsing."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Sequence

from qwen_vl_utils import process_vision_info

PROTOCOL_V2_1 = "v2_1"
MIN_QUERY_FRAMES = 1
MAX_QUERY_FRAMES = 12
DEFAULT_HISTORY_WINDOW = 8
DEFAULT_MAX_PIXELS = 200704

_PROGRESS_ESTIMATE_RE = re.compile(r"Progress\s+Estimate\s*:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%")
_MULTI_QUERY_LINE_RE = re.compile(r"^\s*-\s*Query\s+(\d+)\s*:\s*([0-9]{1,3}(?:\.[0-9]+)?)\s*%\s*$")
_MULTI_QUERY_LOOSE_RE = re.compile(r"Query\s+(\d+)\s*:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%")
_BARE_PCT_RE = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*%")


@dataclass(frozen=True)
class SequencePrediction:
    """Structured output of a v2_1 multi-frame progress prediction."""

    scores: list[float]
    raw_text: str
    thought: str | None = None
    parse_fallback: bool = False

    @property
    def current_progress(self) -> float:
        return self.scores[-1]


def uniform_history_indices(history_length: int, window_frames: int = DEFAULT_HISTORY_WINDOW) -> list[int]:
    """Uniformly sample ``window_frames`` indices over ``0..history_length-1`` ending at the latest frame.

    When ``history_length < window_frames``, earlier frames are repeated to maintain a fixed-length window,
    matching the causal prefix sampling used during v2_1 training and evaluation.
    """
    if history_length < 1:
        raise ValueError(f"history_length must be >= 1, got {history_length}")
    if not MIN_QUERY_FRAMES <= window_frames <= MAX_QUERY_FRAMES:
        raise ValueError(
            f"window_frames must be between {MIN_QUERY_FRAMES} and {MAX_QUERY_FRAMES}, got {window_frames}"
        )
    t = history_length - 1
    if window_frames == 1:
        return [t]
    return [round(i * t / (window_frames - 1)) for i in range(window_frames)]


def build_v2_1_conversation(
    instruction: str,
    references: Sequence,
    progress: Sequence[float],
    query_images: Sequence,
    *,
    max_pixels: int | None = DEFAULT_MAX_PIXELS,
    reference_descriptions: Sequence[str] | None = None,
) -> list[dict]:
    """Build the v2_1 multi-query user message with K references and N (1..12) chronological queries."""
    n_q = len(query_images)
    if not MIN_QUERY_FRAMES <= n_q <= MAX_QUERY_FRAMES:
        raise ValueError(
            f"Protocol v2_1 requires {MIN_QUERY_FRAMES} to {MAX_QUERY_FRAMES} query frames per call, got {n_q}"
        )
    k = len(references)
    if reference_descriptions is not None and len(reference_descriptions) != k:
        raise ValueError("reference_descriptions must have the same length as reference_images")
    extras = {} if max_pixels is None else {"max_pixels": int(max_pixels)}

    content = [
        {
            "type": "text",
            "text": (
                f"Task: {instruction}\n"
                "The following ordered reference keyframes define relative progress for this query. "
                "The first reference means 0% and the last means 100% of this reference segment, "
                "not necessarily completion of the entire task.\n"
                "BEGIN REFERENCE KEYFRAMES\n"
            ),
        }
    ]
    for i, (img, val) in enumerate(zip(references, progress), start=1):
        desc = (reference_descriptions[i - 1] or "").strip() if reference_descriptions is not None else ""
        content.extend(
            [
                {"type": "text", "text": f"Reference {i} of {k}, progress {100.0 * val:.1f}%:\n"},
                {"type": "image", "image": img, **extras},
                {"type": "text", "text": f"\n{desc} \n" if desc else "\n"},
            ]
        )
    content.append({"type": "text", "text": "END REFERENCE KEYFRAMES\n"})

    content.append(
        {
            "type": "text",
            "text": (
                f"BEGIN QUERY FRAMES ({n_q} chronological frames from a test trajectory; "
                "sequence length does not indicate progress)\n"
            ),
        }
    )
    for j, q_img in enumerate(query_images, start=1):
        content.extend(
            [
                {"type": "text", "text": f"Query {j} of {n_q}:\n"},
                {"type": "image", "image": q_img, **extras},
                {"type": "text", "text": "\n"},
            ]
        )

    eval_prompt = (
        "END QUERY FRAMES\n\n"
        f"Evaluate each query frame in chronological order (Query 1 to Query {n_q}) against the task and reference keyframes:\n"
        "1. Decompose the task into subgoals (noting whether each depends on current_state, historical_event, "
        "ordered_event, or count) and identify each reference keyframe's subgoal states (achievement a in [0, 1] "
        "and preparation p in [0, 1]).\n"
        f"2. For each query frame (Query 1 through Query {n_q}), briefly describe its visible observation and evaluate "
        "every subgoal sequentially, using earlier query frames as episodic visual context to track completed "
        "historical events, progress transitions, stalls, or regressions.\n"
        f"3. Summarize the trajectory memory across Query 1 to Query {n_q}.\n"
        f"Finally, provide the Progress Estimate for every query frame (Query 1 to Query {n_q}) as a percentage "
        "in [0.0%, 100.0%] (one decimal place)."
    )
    content.append({"type": "text", "text": eval_prompt})
    return [{"role": "user", "content": content}]


def prepare_v2_1_batch(
    processor,
    instruction: str,
    references: Sequence,
    progress: Sequence[float],
    query_sequences: Sequence[Sequence],
    *,
    max_pixels: int | None = DEFAULT_MAX_PIXELS,
    reference_descriptions: Sequence[str] | None = None,
    enable_thinking: bool = False,
):
    """Prepare a left-padded generation batch for one or more v2_1 multi-frame query sequences."""
    messages = [
        build_v2_1_conversation(
            instruction,
            references,
            progress,
            seq,
            max_pixels=max_pixels,
            reference_descriptions=reference_descriptions,
        )
        for seq in query_sequences
    ]
    texts = [
        processor.apply_chat_template(
            m,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for m in messages
    ]
    images, _ = process_vision_info(messages, image_patch_size=processor.image_processor.patch_size)
    processor.tokenizer.padding_side = "left"
    return processor(
        text=texts,
        images=images,
        padding=True,
        truncation=False,
        do_resize=False,
        return_tensors="pt",
    )


def parse_progress_text(text: str, *, strict_post_think: bool = False) -> float | None:
    """Parse a single ``Progress Estimate: XX.X%`` into ``[0.0, 1.0]``, or return ``None``."""
    if not text:
        return None
    if strict_post_think:
        m = re.match(r"^\s*Progress Estimate:\s*([0-9]{1,3}(?:\.[0-9]+)?)%\s*$", text)
        if m is None:
            return None
        pct = float(m.group(1))
        if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
            return None
        return pct / 100.0

    m = _PROGRESS_ESTIMATE_RE.search(text) or _BARE_PCT_RE.search(text)
    if m is None:
        return None
    pct = float(m.group(1))
    if not math.isfinite(pct):
        return None
    return min(1.0, max(0.0, pct / 100.0))


def parse_multi_progress_text(
    text: str,
    expected_n: int | None = None,
    *,
    strict_post_think: bool = False,
) -> list[float] | list[float | None] | None:
    """Parse ``Progress Estimates:\\n- Query 1: XX.X%\\n...`` into normalized ``[0.0, 1.0]`` floats."""
    if not text:
        return None if strict_post_think else ([None] * int(expected_n) if expected_n is not None else [])
    if strict_post_think:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 2 or lines[0] != "Progress Estimates:":
            return None
        items = lines[1:]
        if expected_n is not None and len(items) != int(expected_n):
            return None
        parsed: list[float] = []
        for idx, ln in enumerate(items, start=1):
            m = _MULTI_QUERY_LINE_RE.match(ln)
            if m is None or int(m.group(1)) != idx:
                return None
            pct = float(m.group(2))
            if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
                return None
            parsed.append(pct / 100.0)
        return parsed

    by_idx: dict[int, float] = {}
    for m in _MULTI_QUERY_LOOSE_RE.finditer(text):
        q_i = int(m.group(1))
        pct = float(m.group(2))
        if math.isfinite(pct) and q_i not in by_idx:
            by_idx[q_i] = min(1.0, max(0.0, pct / 100.0))

    if expected_n is None:
        return [by_idx[k] for k in sorted(by_idx)]

    n = int(expected_n)
    out: list[float | None] = [by_idx.get(j + 1) for j in range(n)]
    if any(v is None for v in out) and not by_idx:
        bare = []
        for m in _BARE_PCT_RE.finditer(text):
            pct = float(m.group(1))
            if math.isfinite(pct):
                bare.append(min(1.0, max(0.0, pct / 100.0)))
        for j in range(min(n, len(bare))):
            out[j] = bare[j]
    return out


def decode_v2_1_response(raw_text: str, expected_n: int, *, enable_thinking: bool = False) -> SequencePrediction:
    """Extract per-query progress values and optional CoT reasoning from raw v2_1 generated text."""
    text = raw_text.strip()
    thought: str | None = None
    if "</think>" in text:
        before_think, after_think = text.split("</think>", 1)
        if enable_thinking or before_think.strip():
            thought = before_think.removeprefix("<think>").strip() or None
        tail = after_think if ("Progress Estimate" in after_think or "Query 1" in after_think) else before_think
    else:
        tail = text
        if enable_thinking and "Progress Estimate" not in text:
            thought = text or None

    strict_vals = parse_multi_progress_text(tail, expected_n=expected_n, strict_post_think=True)
    if strict_vals is not None:
        scores = [min(1.0, max(0.0, float(v))) for v in strict_vals]
        return SequencePrediction(scores=scores, raw_text=text, thought=thought, parse_fallback=False)

    loose = parse_multi_progress_text(tail, expected_n=expected_n, strict_post_think=False)
    assert isinstance(loose, list)
    if any(v is not None for v in loose):
        last_valid = 0.0
        scores = []
        for v in loose:
            if v is not None:
                last_valid = min(1.0, max(0.0, float(v)))
            scores.append(last_valid)
        return SequencePrediction(scores=scores, raw_text=text, thought=thought, parse_fallback=True)

    single = parse_progress_text(tail, strict_post_think=False)
    fallback_val = 0.0 if single is None else min(1.0, max(0.0, float(single)))
    return SequencePrediction(
        scores=[fallback_val] * expected_n,
        raw_text=text,
        thought=thought,
        parse_fallback=True,
    )
