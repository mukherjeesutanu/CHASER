"""Download trained 5-fold CHASER checkpoint bundles (.pt) from GitHub Releases (v1.0.0)."""

import argparse
import os
import urllib.request

BASE_URL = "https://github.com/mukherjeesutanu/CHASER/releases/download/v1.0.0"
DEFAULT_MODELS = ["esm2_150m_ft_top2.pt"]
ALL_MODELS = [
    "esm2_150m_ft_top2.pt",
    "ankh_large_mlp.pt",
    "prott5_xl_mlp.pt",
    "esm2_650m_mlp.pt",
    "esm2_150m_joint_mlp.pt",
    "esm2_150m_mlp.pt",
    "esm2_8m_mlp.pt",
    "esmc_6b_mlp.pt",
]


def main():
    ap = argparse.ArgumentParser(description="Download prebuilt CHASER model weights from GitHub Releases")
    ap.add_argument("--all", action="store_true", help="Download all 8 model ensembles across all 6 pLMs")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    targets = ALL_MODELS if args.all else DEFAULT_MODELS
    for name in targets:
        dest = os.path.join(args.out_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[skip] {name} already exists ({os.path.getsize(dest) / 1e6:.1f} MB)")
            continue
        url = f"{BASE_URL}/{name}"
        print(f"Downloading {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  done ({os.path.getsize(dest) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
