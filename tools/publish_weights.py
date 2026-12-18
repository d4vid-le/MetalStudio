#!/usr/bin/env python3
"""Publish MetalStudio's converted MLX weights to Hugging Face (Model Derivatives).

The weights are derivatives of Apple's FLiTo / LiTo models and stay under Apple's Machine Learning
Research Model License (research purposes only, non-commercial). This script uploads them as a
public Hugging Face model repo together with the license text and a modification disclosure.

Usage:
    export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx   # a WRITE token for the target account
    python tools/publish_weights.py
    python tools/publish_weights.py --repo dbdbdb1/metalstudio-flito-mlx --weights ./weights

Requirements: huggingface_hub >= 0.23 (`pip install huggingface_hub`, or run inside the project's
`.reference/ml-flito` pixi environment where it is already installed).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

MODELS = ["flito_1step", "flito_4step_mfinit", "flito_4step_dmdinit", "flito_teacher_fm"]
DEFAULT_REPO = "dbdbdb1/metalstudio-flito-mlx"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repo id (default: {DEFAULT_REPO})")
    ap.add_argument("--weights", default=str(root / "weights"), help="Folder containing the converted model folders")
    ap.add_argument("--stage", default=str(root / "tools" / "weights_repo"), help="Folder with README.md and the Apple license text")
    ap.add_argument("--models", nargs="*", default=MODELS, help="Which converted folders to upload")
    ap.add_argument("--private", action="store_true", help="Create the repo as private")
    ap.add_argument("--dry-run", action="store_true", help="Only print what would be uploaded")
    args = ap.parse_args()

    weights = Path(args.weights).resolve()
    stage = Path(args.stage).resolve()
    missing = [m for m in args.models if not (weights / m / "manifest.json").exists()]
    if missing:
        print(f"error: missing converted model folders in {weights}: {', '.join(missing)}", file=sys.stderr)
        print("Convert them first with tools/convert_weights.py.", file=sys.stderr)
        return 2
    for f in ["README.md", "LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt"]:
        if not (stage / f).exists():
            print(f"error: missing {stage / f}", file=sys.stderr)
            return 2

    if args.dry_run:
        print(f"Would create/update public repo {args.repo}" + (" (private)" if args.private else ""))
        print(f"  {stage / 'README.md'} -> README.md")
        print(f"  {stage / 'LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt'} -> LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt")
        for m in args.models:
            files = sorted(p.name for p in (weights / m).iterdir() if p.is_file())
            size = sum((weights / m / f).stat().st_size for f in files)
            print(f"  {weights / m} -> {m}/ ({len(files)} files, {size / 1e9:.1f} GB): {', '.join(files)}")
        return 0

    if not os.environ.get("HF_TOKEN"):
        print("note: HF_TOKEN is not set; using the token saved by `hf auth login` (if any).", file=sys.stderr)
    try:
        from huggingface_hub import HfApi, whoami
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError:
        print("error: huggingface_hub is not installed. Run `pip install huggingface_hub` or use the pixi env.", file=sys.stderr)
        return 2

    api = HfApi()
    try:
        me = whoami()
    except Exception as e:  # noqa: BLE001
        print(f"error: not signed in to Hugging Face ({e}). Set HF_TOKEN to a write token.", file=sys.stderr)
        return 1
    print(f"Signed in as {me.get('name')} (token: {me.get('auth', {}).get('accessToken', {}).get('displayName', '?')})", flush=True)

    try:
        api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=args.private)
    except HfHubHTTPError as e:
        print(f"error: could not create repo {args.repo}: {e}", file=sys.stderr)
        print("Hint: the token needs WRITE permission (fine-grained: 'Write access to contents of repos',", file=sys.stderr)
        print("or a classic token with the 'write' role). A read-only token returns 403 Forbidden.", file=sys.stderr)
        return 1
    print(f"Repo ready: https://huggingface.co/{args.repo}", flush=True)

    api.upload_file(path_or_fileobj=str(stage / "README.md"), path_in_repo="README.md",
                    repo_id=args.repo, commit_message="Add README with license + modification disclosure")
    api.upload_file(path_or_fileobj=str(stage / "LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt"),
                    path_in_repo="LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt",
                    repo_id=args.repo, commit_message="Add Apple ML Research Model License")

    for m in args.models:
        t0 = time.time()
        api.upload_folder(repo_id=args.repo, folder_path=str(weights / m), path_in_repo=m,
                          commit_message=f"Add {m} MLX weights (Model Derivative of Apple FLiTo)")
        print(f"uploaded {m} in {time.time() - t0:.0f}s", flush=True)

    print("ALL DONE — MetalStudio's in-app 'Download weights' buttons will now work.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
