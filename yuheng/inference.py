from __future__ import annotations

import math
from os import PathLike
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch
from transformers import AutoProcessor

from .model import load_v2_1_weights, load_weights
from .prompt import prepare_batch
from .protocol_v2_1 import (
    DEFAULT_HISTORY_WINDOW,
    DEFAULT_MAX_PIXELS,
    MAX_QUERY_FRAMES,
    MIN_QUERY_FRAMES,
    SequencePrediction,
    decode_v2_1_response,
    prepare_v2_1_batch,
    uniform_history_indices,
)
from .releases import PROTOCOLS, RELEASES, resolve_model_key

ImageInput = str | PathLike | Image.Image


def _rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as source:
        return source.convert("RGB")


def _validate_references(
    instruction: str,
    reference_images: Sequence[ImageInput],
    reference_progress: Sequence[float],
) -> tuple[str, list[Image.Image], list[float]]:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a nonempty string")
    if isinstance(reference_images, (str, PathLike)):
        raise ValueError("reference_images must be a sequence of images")
    refs = [_rgb(image) for image in reference_images]
    progress = [float(value) for value in reference_progress]
    if not 2 <= len(refs) <= 11:
        raise ValueError("Provide between 2 and 11 reference images")
    if len(progress) != len(refs):
        raise ValueError("reference_progress must have one value per reference image")
    if any(not math.isfinite(p) or p < 0.0 or p > 1.0 for p in progress):
        raise ValueError("reference_progress values must be finite numbers in [0, 1]")
    if any(b < a for a, b in zip(progress, progress[1:])) or progress[-1] <= progress[0]:
        raise ValueError("reference_progress must be nondecreasing with last > first")
    return instruction.strip(), refs, progress


class Yuheng:
    """Load a released Yuheng model once and reuse it across tasks and trajectories.

    Supported protocols:
      - ``v1`` (``4b``, ``27b``): single-frame progress head scoring independent query images.
      - ``v2_1`` (``800m`` / ``0.8b``): pure-VLM multi-frame progress estimation (1–12 chronological
        frames per call) plus stateful streaming history via :meth:`create_session`.
    """

    def __init__(
        self,
        model: str = "4b",
        weights_dir=None,
        *,
        protocol: str | None = None,
        device: str = "cuda:0",
        dtype: str | None = None,
        enable_thinking: bool = False,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ):
        model_key = resolve_model_key(model)
        release = RELEASES[model_key]
        resolved_protocol = release.protocol if protocol is None else protocol.strip().lower()
        if resolved_protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
        if resolved_protocol != release.protocol:
            raise ValueError(
                f"Model {release.subdir} uses protocol {release.protocol!r}, not {resolved_protocol!r}"
            )

        self.model_key = model_key
        self.release = release
        self.protocol = resolved_protocol
        self.enable_thinking = bool(enable_thinking)
        self.max_pixels = int(max_pixels)

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Yuheng requires a CUDA GPU")

        with torch.cuda.device(self.device):
            bf16_ok = torch.cuda.is_bf16_supported()
            if dtype is None:
                dtype = "float16" if self.protocol == "v1" else ("bfloat16" if bf16_ok else "float16")
            if dtype not in ("float16", "bfloat16", "float32"):
                raise ValueError("dtype must be 'float16', 'bfloat16', or 'float32'")
            self.dtype_name = dtype
            self.autocast_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
            if self.autocast_dtype == torch.bfloat16 and not bf16_ok:
                raise RuntimeError("The selected precision mode uses BF16 autocast and requires BF16 support")

        directory = Path(weights_dir) if weights_dir is not None else Path("weights") / release.subdir
        files = [directory / name for name in release.filenames]
        missing = [path.name for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {missing[0]} in {directory}. Run yuheng-download --model {model_key}."
            )

        assets = Path(__file__).parent / "assets" / release.assets_dir
        self.processor = AutoProcessor.from_pretrained(assets, local_files_only=True)
        torch_dtype = getattr(torch, dtype)

        if self.protocol == "v1":
            self.processor.tokenizer.padding_side = "right"
            self.model = load_weights(assets, files, self.device, torch_dtype)
            self._eos_token_ids: list[int] = []
            self._stop_token_set: set[int] = set()
            self._pad_token_id: int | None = None
        else:
            self.processor.tokenizer.padding_side = "left"
            self.model = load_v2_1_weights(assets, files, self.device, torch_dtype)
            tok = self.processor.tokenizer
            eos_ids: list[int] = []
            candidates = (
                tok.convert_tokens_to_ids("<|im_end|>"),
                tok.convert_tokens_to_ids("<|endoftext|>"),
                tok.eos_token_id,
                getattr(self.model.generation_config, "eos_token_id", None),
            )
            for item in candidates:
                if isinstance(item, (list, tuple)):
                    for sub in item:
                        if isinstance(sub, int) and sub >= 0 and sub not in eos_ids:
                            eos_ids.append(sub)
                elif isinstance(item, int) and item >= 0 and item not in eos_ids:
                    eos_ids.append(item)
            self._eos_token_ids = eos_ids or ([tok.eos_token_id] if tok.eos_token_id is not None else [])
            self._stop_token_set = set(self._eos_token_ids)
            self._pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else (
                self._eos_token_ids[0] if self._eos_token_ids else None
            )
            if self._eos_token_ids:
                self.model.generation_config.eos_token_id = self._eos_token_ids
            if self._pad_token_id is not None:
                self.model.generation_config.pad_token_id = self._pad_token_id

    @torch.inference_mode()
    def predict_progress(
        self,
        instruction: str,
        reference_images: Sequence[ImageInput],
        reference_progress: Sequence[float],
        query_images: Sequence[ImageInput],
        *,
        batch_size: int = 1,
        reference_descriptions: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
        return_details: bool = False,
    ) -> list[float] | SequencePrediction:
        """Predict progress values in ``[0, 1]`` for ``query_images``.

        - Under protocol ``v1``: scores any number of independent query frames in chunks of ``batch_size``.
        - Under protocol ``v2_1``: treats ``query_images`` as a single chronological list of 1–12 frames
          and scores all of them jointly in one forward/generation call (returning one float per frame,
          or a :class:`SequencePrediction` when ``return_details=True``).
        """
        if self.protocol == "v2_1":
            if isinstance(query_images, (str, PathLike)):
                raise ValueError("query_images must be a sequence of 1 to 12 images")
            result = self.predict_progress_sequences(
                instruction=instruction,
                reference_images=reference_images,
                reference_progress=reference_progress,
                query_sequences=[list(query_images)],
                batch_size=1,
                reference_descriptions=reference_descriptions,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
                return_details=return_details,
            )
            return result[0]

        if return_details:
            raise ValueError("return_details is only supported under protocol 'v2_1'")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(query_images, (str, PathLike)):
            raise ValueError("query_images must be sequences of images")
        clean_instruction, refs, progress = _validate_references(
            instruction, reference_images, reference_progress
        )
        queries = [_rgb(image) for image in query_images]
        if not queries:
            return []

        scores = []
        for start in range(0, len(queries), batch_size):
            batch = prepare_batch(
                self.processor,
                clean_instruction,
                refs,
                progress,
                queries[start : start + batch_size],
            )
            batch = {name: value.to(self.device) for name, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                predicted = self.model(**batch)
            scores.extend(predicted.float().cpu().tolist())
        return scores

    @torch.inference_mode()
    def predict_progress_sequences(
        self,
        instruction: str,
        reference_images: Sequence[ImageInput],
        reference_progress: Sequence[float],
        query_sequences: Sequence[Sequence[ImageInput]],
        *,
        batch_size: int = 1,
        reference_descriptions: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
        return_details: bool = False,
    ) -> list[list[float]] | list[SequencePrediction]:
        """Core protocol ``v2_1`` multi-frame interface: batch-score one or more 1–12 frame query sequences."""
        if self.protocol != "v2_1":
            raise RuntimeError(
                f"predict_progress_sequences requires protocol 'v2_1', but this model uses {self.protocol!r}"
            )
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        clean_instruction, refs, progress = _validate_references(
            instruction, reference_images, reference_progress
        )
        if not query_sequences:
            return []

        rgb_sequences: list[list[Image.Image]] = []
        for seq in query_sequences:
            if isinstance(seq, (str, PathLike)):
                raise ValueError("Each element of query_sequences must be a sequence of 1 to 12 images")
            frames = [_rgb(img) for img in seq]
            if not MIN_QUERY_FRAMES <= len(frames) <= MAX_QUERY_FRAMES:
                raise ValueError(
                    f"Protocol v2_1 accepts {MIN_QUERY_FRAMES} to {MAX_QUERY_FRAMES} frames per sequence, "
                    f"got {len(frames)}. For longer trajectories, use model.create_session()."
                )
            rgb_sequences.append(frames)

        thinking = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        outputs: list[SequencePrediction] = []
        for start in range(0, len(rgb_sequences), batch_size):
            chunk = rgb_sequences[start : start + batch_size]
            batch = prepare_v2_1_batch(
                self.processor,
                clean_instruction,
                refs,
                progress,
                chunk,
                max_pixels=self.max_pixels,
                reference_descriptions=reference_descriptions,
                enable_thinking=thinking,
            )
            batch = {name: value.to(self.device) for name, value in batch.items()}
            prompt_len = int(batch["input_ids"].shape[1])
            max_n = max(len(seq) for seq in chunk)
            budget = (
                int(max_new_tokens)
                if max_new_tokens is not None
                else (32 + 16 * max_n + (1024 if thinking else 0))
            )
            with torch.autocast(device_type="cuda", dtype=self.autocast_dtype):
                generated = self.model.generate(
                    **batch,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=budget,
                    eos_token_id=self._eos_token_ids or None,
                    pad_token_id=self._pad_token_id,
                )
            gen_ids = generated[:, prompt_len:].detach().cpu()
            del batch, generated

            for row_idx, seq in enumerate(chunk):
                trimmed: list[int] = []
                for tid in gen_ids[row_idx].tolist():
                    if int(tid) in self._stop_token_set:
                        break
                    trimmed.append(int(tid))
                raw_text = self.processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                outputs.append(decode_v2_1_response(raw_text, expected_n=len(seq), enable_thinking=thinking))

        if return_details:
            return outputs
        return [pred.scores for pred in outputs]

    def create_session(
        self,
        instruction: str,
        reference_images: Sequence[ImageInput],
        reference_progress: Sequence[float],
        *,
        window_frames: int = DEFAULT_HISTORY_WINDOW,
        reference_descriptions: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
    ) -> YuhengSession:
        """Create a stateful streaming session that keeps history and uniformly samples ``window_frames``."""
        return YuhengSession(
            self,
            instruction=instruction,
            reference_images=reference_images,
            reference_progress=reference_progress,
            window_frames=window_frames,
            reference_descriptions=reference_descriptions,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
        )


class YuhengSession:
    """Stateful streaming wrapper over protocol ``v2_1``'s multi-frame interface.

    Each :meth:`step` appends the new observation to history, uniformly selects ``window_frames``
    frames across the accumulated history (default 8, always ending at the current frame), and
    invokes the underlying multi-frame prediction interface.
    """

    def __init__(
        self,
        model: Yuheng,
        instruction: str,
        reference_images: Sequence[ImageInput],
        reference_progress: Sequence[float],
        *,
        window_frames: int = DEFAULT_HISTORY_WINDOW,
        reference_descriptions: Sequence[str] | None = None,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
    ):
        if model.protocol != "v2_1":
            raise RuntimeError(
                f"YuhengSession requires a protocol 'v2_1' model, got protocol {model.protocol!r}"
            )
        if not MIN_QUERY_FRAMES <= int(window_frames) <= MAX_QUERY_FRAMES:
            raise ValueError(
                f"window_frames must be between {MIN_QUERY_FRAMES} and {MAX_QUERY_FRAMES}, got {window_frames}"
            )
        clean_instruction, refs, progress = _validate_references(
            instruction, reference_images, reference_progress
        )
        self.model = model
        self.instruction = clean_instruction
        self.reference_images = refs
        self.reference_progress = progress
        self.window_frames = int(window_frames)
        self.reference_descriptions = (
            list(reference_descriptions) if reference_descriptions is not None else None
        )
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.history: list[Image.Image] = []
        self.last_result: SequencePrediction | None = None

    @property
    def history_length(self) -> int:
        return len(self.history)

    def reset(self) -> None:
        """Clear accumulated trajectory history to start a new episode."""
        self.history.clear()
        self.last_result = None

    def current_window_indices(self) -> list[int]:
        """Return the history indices currently selected for the latest frame."""
        return uniform_history_indices(len(self.history), self.window_frames)

    def step(
        self,
        frame: ImageInput,
        *,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
        return_details: bool = False,
    ) -> float | SequencePrediction:
        """Append one new frame, uniformly sample history ending at this frame, and score it."""
        self.history.append(_rgb(frame))
        indices = uniform_history_indices(len(self.history), self.window_frames)
        window = [self.history[i] for i in indices]
        result = self.model.predict_progress(
            instruction=self.instruction,
            reference_images=self.reference_images,
            reference_progress=self.reference_progress,
            query_images=window,
            reference_descriptions=self.reference_descriptions,
            enable_thinking=self.enable_thinking if enable_thinking is None else enable_thinking,
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            return_details=True,
        )
        assert isinstance(result, SequencePrediction)
        self.last_result = result
        return result if return_details else result.current_progress

    def predict_trajectory(
        self,
        frames: Sequence[ImageInput],
        *,
        batch_size: int = 1,
        reset: bool = True,
        enable_thinking: bool | None = None,
        max_new_tokens: int | None = None,
        return_details: bool = False,
    ) -> list[float] | list[SequencePrediction]:
        """Score a full trajectory using the exact same causal uniform history window, batched for speed."""
        if isinstance(frames, (str, PathLike)):
            raise ValueError("frames must be a sequence of images")
        if reset:
            self.reset()
        rgb_frames = [_rgb(f) for f in frames]
        if not rgb_frames:
            return []

        windows: list[list[Image.Image]] = []
        for img in rgb_frames:
            self.history.append(img)
            indices = uniform_history_indices(len(self.history), self.window_frames)
            windows.append([self.history[i] for i in indices])

        results = self.model.predict_progress_sequences(
            instruction=self.instruction,
            reference_images=self.reference_images,
            reference_progress=self.reference_progress,
            query_sequences=windows,
            batch_size=batch_size,
            reference_descriptions=self.reference_descriptions,
            enable_thinking=self.enable_thinking if enable_thinking is None else enable_thinking,
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            return_details=True,
        )
        assert isinstance(results, list)
        self.last_result = results[-1]
        if return_details:
            return results
        return [res.current_progress for res in results]
