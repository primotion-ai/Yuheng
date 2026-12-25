import argparse
import os
from pathlib import Path

from .releases import RELEASES, resolve_model_key


def main():
    parser = argparse.ArgumentParser(description="Download the published Yuheng weights")
    parser.add_argument(
        "--model",
        choices=["4b", "27b", "800m", "0.8b", "both", "all"],
        required=True,
        help="Model to download ('both' downloads 4b and 27b; 'all' downloads all models)",
    )
    parser.add_argument("--source", choices=["official", "mirror"], default="official")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("weights"),
        help="Parent directory for downloaded model subdirectories (e.g. Yuheng-4B, Yuheng-27B, Yuheng2-800M)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve remote files and sizes without downloading")
    args = parser.parse_args()
    endpoint = {"official": "https://huggingface.co", "mirror": "https://hf-mirror.com"}[args.source]
    os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import snapshot_download

    if args.model == "both":
        keys = ["4b", "27b"]
    elif args.model == "all":
        keys = list(RELEASES)
    else:
        keys = [resolve_model_key(args.model)]

    for key in keys:
        model = RELEASES[key]
        directory = args.output_dir / model.subdir
        repo_paths = [f"{model.subdir}/{name}" for name in model.filenames]
        info = snapshot_download(
            model.repo,
            revision=model.revision,
            endpoint=endpoint,
            token=False,
            allow_patterns=repo_paths,
            local_dir=args.output_dir,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            if {f.filename for f in info} != set(repo_paths):
                raise RuntimeError(f"Incomplete weight listing from {endpoint}")
            print(f"{model.repo}/{model.subdir}: {len(info)} files, {sum(f.file_size for f in info):,} bytes -> {directory}")
        else:
            missing = [name for name in model.filenames if not (directory / name).is_file()]
            if missing:
                raise RuntimeError(f"Missing downloaded weights in {directory}: {missing}")
            print(directory.resolve())


if __name__ == "__main__":
    main()
