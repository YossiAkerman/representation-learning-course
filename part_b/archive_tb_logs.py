"""Archive TensorBoard event files without datasets or model weights.

    python archive_tb_logs.py --output tb_logs_archive.tar.gz

The archive is built only from tb_logs/. A checkpoint, encoder file, or a
dataset directory inside that tree stops the archive instead of being skipped.
"""

import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "tb_logs"
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors"}
FORBIDDEN_PARTS = {"dataset", "datasets", "checkpoints", "checkpoint", "data"}


def iter_events(logs):
    if not logs.is_dir():
        raise SystemExit(f"No TensorBoard directory at {logs.name}.")
    files = []
    for path in sorted(logs.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(logs)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or any(part in FORBIDDEN_PARTS for part in relative.parts):
            raise SystemExit(f"Refusing to archive {relative}. It is a dataset or a model file.")
        files.append(path)
    if not files:
        raise SystemExit("tb_logs has no files to archive.")
    return files


def archive(logs, output):
    output = Path(output)
    if output.exists():
        raise SystemExit(f"{output.name} already exists. Choose another output name.")
    files = iter_events(logs)
    with tarfile.open(output, "w:gz") as bundle:
        for path in files:
            bundle.add(path, arcname=str(Path("tb_logs") / path.relative_to(logs)))
    return len(files)


def main():
    parser = argparse.ArgumentParser(description="Archive tb_logs without weights or datasets.")
    parser.add_argument("--output", default="tb_logs_archive.tar.gz")
    parser.add_argument("--logs", default=str(LOGS))
    args = parser.parse_args()
    count = archive(Path(args.logs), args.output)
    print(f"Archived {count} TensorBoard files to {Path(args.output).name}.")


if __name__ == "__main__":
    main()
