<div align="center">

# Yuheng

**Yuheng: Toward Universal Progress Modeling through In-Context Learning and Semantic Alignment**

[![Project Page](https://img.shields.io/badge/Project-Page-76B900)](https://primotion-ai.github.io/yuheng.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.38542-b31b1b)](https://arxiv.org/abs/2611.38542)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/primotion-ai/Yuheng)
[![Playground](https://img.shields.io/badge/Demo-Playground-f97316)](https://primotion-ai.github.io/yuheng.github.io/playground.html)
[![WeChat](https://img.shields.io/badge/WeChat-Group-07C160?logo=wechat&logoColor=fff)](#discussion-wechat-group)

<a href="https://primotion-ai.github.io/yuheng.github.io/assets/project-video/project-video.mp4"><img src="assets/project-video-preview.webp" width="100%" alt="Yuheng project video showing reference keyframes and predicted progress across robot and human demonstrations"></a>

▶ [Watch the full project video with sound](https://primotion-ai.github.io/yuheng.github.io/assets/project-video/project-video.mp4) (1:48)

</div>

Yuheng estimates how much of a robot task has been completed in a given image. Choose keyframes from one successful demonstration and assign a progress value to each milestone. Given the task instruction, those labeled keyframes, and a new image, Yuheng predicts progress on your scale.

The same reference lets you compare attempts that move at different speeds, stop partway through, or use different embodiments, such as a human hand and a robot gripper. This repository provides the inference code for protocol `v1` (`Yuheng-4B`, `Yuheng-27B`) and protocol `v2_1` (`Yuheng2-800M`), along with a two-trajectory example.

## Models

| Model | Protocol | Hugging Face weights | Download size |
| --- | :---: | --- | ---: |
| Yuheng-4B | `v1` | [primotion-ai/Yuheng (`Yuheng-4B`)](https://huggingface.co/primotion-ai/Yuheng/tree/main/Yuheng-4B) | 17.76 GB |
| Yuheng-27B | `v1` | [primotion-ai/Yuheng (`Yuheng-27B`)](https://huggingface.co/primotion-ai/Yuheng/tree/main/Yuheng-27B) | 104.35 GB |
| Yuheng2-800M | `v2_1` | [primotion-ai/Yuheng (`Yuheng2-800M`)](https://huggingface.co/primotion-ai/Yuheng/tree/main/Yuheng2-800M) | 3.41 GB |

- **Protocol `v1`** (`Yuheng-4B`, `Yuheng-27B`): single-frame progress head that scores independent query images.
- **Protocol `v2_1`** (`Yuheng2-800M`): pure-VLM multi-frame progress modeling (`1–12` chronological query frames per call, plus stateful auto-history streaming that uniformly samples 8 frames ending at the current frame, and optional CoT thinking mode).

The package includes each model's tokenizer, image processor, chat template, and architecture configuration. Inference runs offline once the weights are on disk.

## Quick start

Use Python 3.10 or later and an NVIDIA CUDA GPU with FP16 support. Install CUDA builds of PyTorch 2.8.0 and torchvision 0.23.0 compatible with your driver. From the repository root, install the package, download the 4B weights, and run the handoff example.

```bash
python -m pip install .
yuheng-download --model 4b --source official
python example_inference.py --model 4b
```

The task is “Grab the drink and perform a two-handed handoff.” The script uses seven keyframes from the successful demonstration, assigns them evenly spaced values from 0 to 1, and scores all 32 frames of each attempt on that scale, including the failed handoff.

The script writes `outputs/Yuheng-4B.json` with the reference indices and assigned values, plus a frame index, image path, and predicted progress for every query. The [task instruction](example/instruction.txt) and [reference keyframe selection](example/keyframe.txt) are included with the example. The first line of the selection file identifies the successful trajectory and the second lists its frame indices.

To run the 27B (`v1`) or 800M (`v2_1`) model, pass `--model 27b` or `--model 800m` (alias `0.8b`):

```bash
yuheng-download --model 800m --source official
python example_inference.py --model 800m --query-frames 8
```

Results go to `outputs/Yuheng-4B.json`, `outputs/Yuheng-27B.json`, or `outputs/Yuheng2-800M.json`. For `v2_1`, add `--thinking` to enable chain-of-thought reasoning. The downloader stores weights under `weights/Yuheng-4B/`, `weights/Yuheng-27B/`, or `weights/Yuheng2-800M/`.

### Download options

- `--source mirror` to download from hf-mirror.com.
- `--dry-run` to check file counts and sizes before downloading.
- `--model both` to download both `v1` models (`4b` and `27b`), or `--model all` to download all models (`4b`, `27b`, and `800m`).
- `--output-dir DIR` to choose a different parent directory. Pass the resulting model directory to the example with `--weights-dir`.

The equivalent module entry point is `python -m yuheng.download`.

## Python API

### Protocol `v1` (`Yuheng-4B` / `Yuheng-27B`)

The example below uses three milestones from the bundled handoff and assigns the middle one a progress value of 0.35. It scores the final image of each attempt against that reference.

```python
from pathlib import Path
from yuheng import Yuheng

example = Path("example")
model = Yuheng("4b")  # protocol="v1" selected automatically
scores = model.predict_progress(
    instruction=(example / "instruction.txt").read_text().strip(),
    reference_images=[example / "1-success" / f"{i}.png" for i in (0, 15, 31)],
    reference_progress=[0.0, 0.35, 1.0],
    query_images=[example / "1-success/31.png", example / "2-fail/31.png"],
    batch_size=2,
)
print(scores)  # One float per query, in input order.
```

Pass local image paths or PIL images. Supply 2–11 reference images with one value per image in nondecreasing order. Values must lie in `[0, 1]`, and the last must exceed the first. A reference can cover only part of a task. For example, values of `[0.2, 0.35, 0.8]` give predictions in `[0.2, 0.8]`.

Under `v1`, the model scores each query independently, including images that also appear in the reference. Its progress head applies softmax to the reference logits and returns a weighted mean of the supplied progress values. Reuse the loaded model across tasks and set `batch_size` to control the number of queries per forward pass.

### Protocol `v2_1` (`Yuheng2-800M`)

Protocol `v2_1` takes a chronological sequence of **1 to 12 query frames** in a single forward/generation call and outputs a progress value for every frame in the sequence. Two convenience interfaces wrap the core multi-frame engine (`predict_progress_sequences`):

#### 1. Direct list input (`1` frame or `1–12` frames)

```python
from pathlib import Path
from yuheng import Yuheng

example = Path("example")
instruction = (example / "instruction.txt").read_text().strip()
ref_images = [example / "1-success" / f"{i}.png" for i in (0, 15, 31)]
ref_progress = [0.0, 0.35, 1.0]

model = Yuheng("800m")  # alias "0.8b"; protocol="v2_1" selected automatically

# Single-frame query (1 frame)
score_1f = model.predict_progress(
    instruction=instruction,
    reference_images=ref_images,
    reference_progress=ref_progress,
    query_images=[example / "1-success/31.png"],
)

# Multi-frame query (1 to 12 chronological frames in one call)
scores_mf = model.predict_progress(
    instruction=instruction,
    reference_images=ref_images,
    reference_progress=ref_progress,
    query_images=[example / "1-success" / f"{i}.png" for i in (0, 8, 16, 24, 31)],
)
print(scores_mf)  # One float per query frame in order; scores_mf[-1] is the latest frame.
```

#### 2. Automatic history streaming (`YuhengSession`, uniformly sampling 8 frames)

For online or rollout-by-rollout inference, create a stateful session. Each `step(frame)` call saves the new frame into history, uniformly samples `window_frames` frames across `0..t` (default `8`, always ending at the current frame), and calls the multi-frame interface:

```python
session = model.create_session(
    instruction=instruction,
    reference_images=ref_images,
    reference_progress=ref_progress,
    window_frames=8,  # 1-12; default 8
)

# Online step-by-step scoring
for i in range(32):
    progress = session.step(example / "1-success" / f"{i}.png")
    print(f"frame {i:02d}: {progress:.3f}")

# Reset accumulated history for a new rollout on the same task
session.reset()

# Or batch-score an offline trajectory with the exact same causal 8-frame sampling
frames = [example / "2-fail" / f"{i}.png" for i in range(32)]
fail_scores = session.predict_trajectory(frames, batch_size=4)
```

Pass `enable_thinking=True` (either on `Yuheng("800m", enable_thinking=True)` or per call) to enable chain-of-thought reasoning, and `return_details=True` to receive a `SequencePrediction` containing `.scores`, `.current_progress`, `.thought`, and `.raw_text`. For batching multiple custom multi-frame lists in one call, use `model.predict_progress_sequences(...)`.

## GPU memory and precision

The `v1` models (`4b`, `27b`) load their weights in FP16 and use FP16 autocast by default. `Yuheng2-800M` (`v2_1`) defaults to BF16 weights (`1.62 GiB` resident on GPU) and BF16 autocast (falling back to FP16 when BF16 is unavailable). The table shows peak GPU memory allocated by PyTorch during `v1` prediction on one NVIDIA B200 with a query batch size of 2. Each peak includes the resident model weights.

| Model | FP16 weights | Handoff example peak (7 references, 568 × 320) | OOD sample peak (6 references, 640 × 480) |
| --- | ---: | ---: | ---: |
| Yuheng-4B | 8.27 GiB | 8.92 GiB | 9.19 GiB |
| Yuheng-27B | 48.59 GiB | 49.43 GiB | 49.94 GiB |

The example script reports its own peak using `torch.cuda.max_memory_allocated()`. Total device memory shown by `nvidia-smi` can be higher because it includes the CUDA context and reserved memory. Image resolution, reference count, and query batch size affect the peak. Use `--batch-size 1` in the example to reduce query batch memory.

Use `Yuheng("27b", weights_dir="/path/to/Yuheng-27B", device="cuda:1")` to select a weight directory and GPU. Set `dtype="float32"` for the original evaluation precision (FP32 weights and BF16 autocast), or `dtype="bfloat16"` for BF16 weights and autocast. Both alternatives require BF16 support. Scores can vary slightly with precision.

The 27B and 800M models use the Transformers implementation of Qwen3.5 linear attention. The original evaluation used fused kernels available with compatible versions of FLA and causal-conv1d.

## Discussion (WeChat Group)

Scan either QR code in WeChat to join a Yuheng discussion group.

| WeChat Group 3 | WeChat Group 4 |
| :---: | :---: |
| [<img src="assets/wechat3.png" alt="QR code for Yuheng WeChat group 3" width="260">](assets/wechat3.png) | [<img src="assets/wechat4.png" alt="QR code for Yuheng WeChat group 4" width="260">](assets/wechat4.png) |

## Acknowledgments

The model configurations and processor assets come from Qwen3-VL-4B-Instruct, Qwen3.8-27B, and Qwen3.5-0.8B. Their license is included in [assets/LICENSE](yuheng/assets/LICENSE).

## Citation

If you find Yuheng useful in your research, please consider citing:

```bibtex
@misc{liu2026yuhenguniversalprogressmodeling,
      title={Yuheng: Toward Universal Progress Modeling through In-Context Learning and Semantic Alignment},
      author={Zihao Liu and Chunfeng Wang and Xinpan Meng and Siyi Lang and Yifan Bai and Xinyuan Chang and Zhiheng Ma},
      year={2026},
      eprint={2611.38542},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.38542},
}
```
