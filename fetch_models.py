"""Fetch the exact upstream architecture files used for training."""
import argparse
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "SSFTTnet.py": (
        "zgr6010/HSI_SSFTT/994f5d72e4cf22e92d9b5ab9743e33dfdf642e1d/cls_SSFTT_IP/SSFTTnet.py",
        "c2a6bb96b0f1ccd93c7790adf8a194707202b68f",
    ),
    "hyperrope_vit.py": (
        "zirakkk/hyperrope-sst/4cce03f7bb4871476a691ec9afc774cb9a81ac97/models/hyperrope_vit.py",
        "6ebeb8ae8ad50acd65d6495b62a7a8a66c663394",
    ),
    "hyper2Drope.json": (
        "zirakkk/hyperrope-sst/4cce03f7bb4871476a691ec9afc774cb9a81ac97/configs/hyper2Drope.json",
        "c7595c0cbe629a9c76f4c2890f71ae11501926d7",
    ),
    "DSFormer.py": (
        "YichuXu/DSFormer/19d48315c79b3e1cf20672743922fdc6dc1cf63a/models/DSFormer.py",
        "ef67b0af2c47320cf211b16dc59c6b8bfab70049",
    ),
}
MODEL_FILES = {
    "SSFTT": ("SSFTTnet.py",),
    "HyperRoPE-SST": ("hyperrope_vit.py", "hyper2Drope.json"),
    "DSFormer": ("DSFormer.py",),
}
DEFAULT_DIR = Path(__file__).resolve().parent / ".models"


def verify(name, content):
    header = f"blob {len(content)}\0".encode()
    if sha1(header + content).hexdigest() != SOURCES[name][1]:
        raise ValueError(f"{name} differs from the pinned Git blob.")


def model_file(directory, name):
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python fetch_models.py with the same --models-dir.")
    verify(name, path.read_bytes())
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--model", choices=MODEL_FILES, action="append",
                        help="Download only these architectures. Defaults to all three.")
    args = parser.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    for model in args.model or MODEL_FILES:
        for name in MODEL_FILES[model]:
            path = args.models_dir / name
            if path.exists():
                model_file(args.models_dir, name)
            else:
                url = "https://raw.githubusercontent.com/" + SOURCES[name][0]
                with urlopen(url, timeout=30) as response:
                    content = response.read()
                verify(name, content)
                with path.open("xb") as out:
                    out.write(content)
            print(f"Verified {name}")


if __name__ == "__main__":
    main()
