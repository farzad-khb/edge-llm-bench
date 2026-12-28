#!/usr/bin/env python3
"""Download a Hugging Face model to /opt/ai/models."""

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_BASE = "/opt/ai/models"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model to a local directory."
    )
    parser.add_argument(
        "model_id",
        nargs="?",
        default=None,
        help="Hugging Face model ID (e.g. 'Qwen/Qwen2.5-1.5B-Instruct'). "
             "Can also be provided with --model-id.",
    )
    parser.add_argument(
        "--model-id",
        dest="model_id_flag",
        default=None,
        help="Explicit Hugging Face model ID (overrides positional).",
    )
    parser.add_argument(
        "--local-name",
        default=None,
        help="Custom folder name inside /opt/ai/models/ (default: model ID basename).",
    )
    parser.add_argument(
        "--base-dir",
        default=DEFAULT_BASE,
        help=f"Base directory for models (default: {DEFAULT_BASE}).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume partial downloads (default: True).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Disable resume (start fresh).",
    )
    parser.add_argument(
        "--ignore",
        nargs="*",
        default=["*.md", "*.msgpack", "*.h5", "*.onnx", "*.ot"],
        help="Glob patterns to skip (default: docs and non-PyTorch weights).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model_id = args.model_id_flag or args.model_id
    if not model_id:
        print("Error: No model ID provided. Use positional argument or --model-id.")
        sys.exit(1)

    local_name = args.local_name or model_id.split("/")[-1]
    local_dir = Path(args.base_dir) / local_name

    local_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {model_id} to {local_dir} ...")
    print(f"Resume: {args.resume}, Ignore patterns: {args.ignore}")

    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            ignore_patterns=args.ignore,
            resume_download=args.resume,
        )
        print(f"✓ Successfully downloaded to {local_dir}")
    except Exception as e:
        print(f"✗ Failed: {e}", file=sys.stderr)
        sys.exit(1)

    print("\nContents:")
    for f in sorted(local_dir.iterdir()):
        print(f"  {f.name} ({'dir' if f.is_dir() else 'file'})")


if __name__ == "__main__":
    main()
