#!/usr/bin/env python3
"""Stage and upload CHASER directly to a Hugging Face Docker Space.

Prerequisites:
  1. Run `hf auth login` (or pass `--token hf_...`)
  2. Run `python3 deploy_hf_space.py --repo <your-username>/chaser`
"""

import argparse
import os
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.abspath(__file__))


def stage_space(dst: str):
    copy_files = [
        ("Dockerfile", "Dockerfile"),
        ("SPACES_README.md", "README.md"),
        ("requirements_hf.txt", "requirements_hf.txt"),
        ("outputs/champ_7fee.json", "outputs/champ_7fee.json"),
        ("outputs/sert_benchmark.json", "outputs/sert_benchmark.json"),
        ("outputs/atlas_uniprot_full.json", "outputs/atlas_uniprot_full.json"),
        ("data/champ_7fee/7fee_fixed.pdb", "data/champ_7fee/7fee_fixed.pdb"),
        ("data/sert/7LIA.pdb", "data/sert/7LIA.pdb"),
    ]
    for src_rel, dst_rel in copy_files:
        src_p = os.path.join(ROOT, src_rel)
        dst_p = os.path.join(dst, dst_rel)
        os.makedirs(os.path.dirname(dst_p), exist_ok=True)
        shutil.copy2(src_p, dst_p)

    # Copy app/ (excluding __pycache__) and models/*.pt
    shutil.copytree(
        os.path.join(ROOT, "app"),
        os.path.join(dst, "app"),
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "train_*.py"),
    )
    os.makedirs(os.path.join(dst, "models"), exist_ok=True)
    for fn in sorted(os.listdir(os.path.join(ROOT, "models"))):
        if fn.endswith(".pt"):
            shutil.copy2(os.path.join(ROOT, "models", fn), os.path.join(dst, "models", fn))


def main():
    ap = argparse.ArgumentParser(description="Deploy CHASER to Hugging Face Spaces")
    ap.add_argument("--repo", required=True, help="Target HF Space repo ID, e.g. sutanu/chaser")
    ap.add_argument("--token", default=None, help="Optional HF write token (uses saved login token if omitted)")
    ap.add_argument("--private", action="store_true", help="Create Space as private")
    ap.add_argument("--hardware", default="cpu-basic", help="HF Space hardware tier (e.g. cpu-basic, cpu-upgrade, t4-small)")
    args = ap.parse_args()

    api = HfApi(token=args.token)
    api.create_repo(
        repo_id=args.repo,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        stage_space(tmp)
        print(f"Uploading Space bundle to https://huggingface.co/spaces/{args.repo} ...")
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.repo,
            repo_type="space",
            commit_message="Upload CHASER multi-model Docker Space",
        )
    print(f"\nDeployed! Open your Space at: https://huggingface.co/spaces/{args.repo}")


if __name__ == "__main__":
    main()
