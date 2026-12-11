"""Record the library versions used to read these results.

    python record_environment.py

The file is results/environment.json. It stores versions, the operating
system, the accelerator kind, the project seed, and the source commit.
Environment variables and local paths are not recorded.
"""

import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
DESTINATION = ROOT / "results" / "environment.json"
PACKAGES = (
    "torch",
    "torchvision",
    "pytorch-lightning",
    "torchmetrics",
    "tensorboard",
    "matplotlib",
    "datasets",
    "Pillow",
    "numpy",
)


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_text(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()


def accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def snapshot():
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": package_version("torchvision"),
        "pytorch_lightning": package_version("pytorch-lightning"),
        "packages": {name: package_version(name) for name in PACKAGES},
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "accelerator": accelerator(),
        "seed": 42,
        "commit": git_text("rev-parse", "HEAD"),
        "branch": git_text("rev-parse", "--abbrev-ref", "HEAD"),
    }


def main():
    payload = snapshot()
    text = json.dumps(payload, indent=2) + "\n"
    private = (str(Path.home()), str(ROOT), str(REPOSITORY))
    if any(item and item in text for item in private):
        raise SystemExit("Refusing to write an environment record that contains a local path.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(text, newline="\n")
    print(f"Saved {DESTINATION.name}")


if __name__ == "__main__":
    main()
