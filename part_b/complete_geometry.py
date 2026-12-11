"""Validation geometry with the full per-dimension standard deviation.

This reads existing SimCLR checkpoints. It does not train, and it does not
open the official test split. New files go to results/geometry_complete/.
The historical results/*_geometry_val.json files are left as they are.

    python complete_geometry.py --dry-run
    python complete_geometry.py --experiment b1_full_ntxent_t0p07
    python complete_geometry.py

encoder.pt has no projection head. Geometry on z loads last.ckpt, which does.
"""

import argparse
import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from evaluate import run_geometry

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
CHECKPOINTS = ROOT / "checkpoints"
EVIDENCE = ROOT / "results" / "geometry_complete"
FIGURES = ROOT / "figures" / "geometry_complete"
EXPECTED_SIMCLR = 32
PROVENANCE = "geometry_complete"

LOSS_COMPARISON = (
    ("b1_full_ntxent_t0p07", "NT-Xent"),
    ("b1_full_logistic_t0p07", "NT-Logistic"),
    ("b1_full_triplet_m1p0", "Margin Triplet"),
)
AUGMENTATION_COMPARISON = (
    ("b1_batch64_ntxent_t0p07", "Full SimCLR, 10 epochs"),
    ("b2_selected", "Crop Only, 10 epochs"),
)


def read_config(path):
    spec = importlib.util.spec_from_file_location(f"geometry.{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {key: getattr(module, key) for key in dir(module) if key.isupper()}


def checkpoint_issues(path):
    """A SimCLR checkpoint contains the encoder and the projection head.

    A linear-probe checkpoint has neither a projector nor a reason to be scored
    here. The zip header is enough; the weights are not loaded.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return ["missing checkpoint"]
    try:
        with zipfile.ZipFile(path) as archive:
            data_name = next(name for name in archive.namelist() if name.endswith("data.pkl"))
            payload = archive.read(data_name)
    except (OSError, zipfile.BadZipFile, StopIteration) as exc:
        return [f"unreadable checkpoint ({exc.__class__.__name__})"]
    text = payload.decode("latin1")
    issues = []
    if "projector.0.weight" not in text:
        issues.append("checkpoint has no projection head")
    if "encoder.0.weight" not in text:
        issues.append("checkpoint has no encoder")
    if "freeze_encoder" in text:
        issues.append("checkpoint is a linear probe")
    return issues


def config_issues(name, loaded):
    issues = []
    if loaded.get("MODEL") != "simclr":
        issues.append(f"MODEL is {loaded.get('MODEL')!r}")
    if loaded.get("EVAL_ONLY"):
        issues.append("evaluation-only config")
    if loaded.get("DATASET") != "tinyimagenet":
        issues.append(f"DATASET is {loaded.get('DATASET')!r}")
    if loaded.get("ALLOW_TEST") is not False:
        issues.append("ALLOW_TEST is not false")
    if loaded.get("LATENT_DIM") != 256 or loaded.get("PROJECTOR_DIM") != 128:
        issues.append("latent or projection width is not 256 and 128")
    if loaded.get("SEED") != 42:
        issues.append(f"SEED is {loaded.get('SEED')!r}")
    if not loaded.get("AUGMENTATIONS"):
        issues.append("AUGMENTATIONS is empty")
    if loaded.get("EXPERIMENT_NAME") != name:
        issues.append(f"EXPERIMENT_NAME is {loaded.get('EXPERIMENT_NAME')!r}")
    expected_dir = f"checkpoints/{name}"
    if loaded.get("CHECKPOINT_DIR") != expected_dir:
        issues.append(f"CHECKPOINT_DIR is {loaded.get('CHECKPOINT_DIR')!r}")
    return issues


def discover():
    """Every trained SimCLR config. Probes and CIFAR eval-only files are excluded."""
    rows = []
    for path in sorted(CONFIGS.glob("*.py")):
        loaded = read_config(path)
        if loaded.get("MODEL") != "simclr" or loaded.get("EVAL_ONLY"):
            continue
        issues = config_issues(path.stem, loaded)
        issues.extend(checkpoint_issues(CHECKPOINTS / path.stem / "last.ckpt"))
        rows.append({
            "name": path.stem,
            "config": loaded,
            "checkpoint": f"checkpoints/{path.stem}/last.ckpt",
            "issues": issues,
        })
    return rows


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", newline="\n")


def run_experiment(record):
    """One validation pass. The official test dataset is not requested."""
    config.load(record["name"])
    if getattr(config, "EVAL_ONLY", False) or getattr(config, "MODEL", "") != "simclr":
        raise ValueError(f"{record['name']} is not a SimCLR training config")
    payload = run_geometry(
        "val",
        destination=EVIDENCE,
        extra={
            "provenance": PROVENANCE,
            "checkpoint": record["checkpoint"],
            "loss_name": config.LOSS_NAME,
            "temperature": config.TEMPERATURE,
            "margin": config.MARGIN,
            "batch_size": config.BATCH_SIZE,
            "epochs": config.NUM_EPOCHS,
            "augmentations": list(config.AUGMENTATIONS),
            "seed": config.SEED,
        },
    )
    if payload.get("split") != "val":
        raise RuntimeError(f"{record['name']} geometry split is {payload.get('split')!r}")
    if payload.get("projection_dim") != 128 or payload.get("latent_dim") != 256:
        raise RuntimeError(
            f"{record['name']} widths are z {payload.get('projection_dim')} and h {payload.get('latent_dim')}"
        )
    return payload


def _rows_from_payload(payload):
    summary = {
        "experiment": payload["experiment"],
        "split": payload["split"],
        "provenance": payload.get("provenance", ""),
        "loss_name": payload.get("loss_name", ""),
        "temperature": payload.get("temperature", ""),
        "margin": payload.get("margin", ""),
        "batch_size": payload.get("batch_size", ""),
        "epochs": payload.get("epochs", ""),
        "augmentations": "+".join(payload.get("augmentations") or []),
        "seed": payload.get("seed", ""),
        "checkpoint": payload.get("checkpoint", ""),
        "alignment_z": payload["alignment_z"],
        "uniformity_z": payload["uniformity_z"],
        "collapse_std_z_mean": payload["collapse_std_z_mean"],
        "collapse_std_z_min": payload["collapse_std_z_min"],
        "alignment_h": payload["alignment_h"],
        "uniformity_h": payload["uniformity_h"],
        "collapse_std_h_mean": payload["collapse_std_h_mean"],
        "collapse_std_h_min": payload["collapse_std_h_min"],
        "projection_dim": payload["projection_dim"],
        "latent_dim": payload["latent_dim"],
        "num_embeddings": payload["num_embeddings"],
    }
    detail = []
    for space, key in (("z", "collapse_std_z_per_dim"), ("h", "collapse_std_h_per_dim")):
        for index, value in enumerate(payload[key]):
            detail.append({
                "experiment": payload["experiment"],
                "split": payload["split"],
                "provenance": payload.get("provenance", ""),
                "space": space,
                "dimension": index,
                "collapse_std": value,
            })
    return summary, detail


def write_tables(evidence_dir):
    """One summary row per experiment, and one detail row per dimension."""
    summaries = []
    details = []
    for path in sorted(evidence_dir.glob("*_geometry_val.json")):
        payload = json.loads(path.read_text())
        if payload.get("provenance") != PROVENANCE or payload.get("split") != "val":
            raise ValueError(f"{path.name} is not validation geometry_complete evidence")
        summary, detail = _rows_from_payload(payload)
        summaries.append(summary)
        details.extend(detail)
    summary_path = evidence_dir / "geometry_summary.csv"
    detail_path = evidence_dir / "geometry_per_dim.csv"
    _write_csv(summary_path, summaries)
    _write_csv(detail_path, details)
    return summary_path, detail_path


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["experiment"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _series(evidence_dir, specs):
    found = []
    missing = []
    for name, label in specs:
        path = evidence_dir / f"{name}_geometry_val.json"
        if not path.is_file():
            missing.append(name)
            continue
        payload = json.loads(path.read_text())
        found.append((label, payload["collapse_std_z_per_dim"], payload["collapse_std_h_per_dim"]))
    return found, missing


def _plot(series, path, title):
    figure, axes = plt.subplots(2, 1, figsize=(10, 6))
    for label, z_values, h_values in series:
        axes[0].plot(range(len(z_values)), z_values, label=label, linewidth=1.2)
        axes[1].plot(range(len(h_values)), h_values, label=label, linewidth=1.2)
    axes[0].set_title("L2-normalized projection z")
    axes[1].set_title("L2-normalized encoder h")
    for axis in axes:
        axis.set_xlabel("dimension")
        axis.set_ylabel("population std")
        axis.legend()
        axis.grid(True, linewidth=0.3)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_comparison_plots(evidence_dir, figure_dir):
    """The batch-256 loss trio, and the 10-epoch full recipe against crop only."""
    written = []
    missing = []
    jobs = (
        (LOSS_COMPARISON, figure_dir / "batch256_losses_per_dim_std.png", "Batch 256, full recipe, 10 epochs"),
        (
            AUGMENTATION_COMPARISON,
            figure_dir / "augmentation_full_vs_crop_per_dim_std.png",
            "Batch 64, NT-Xent 0.07, 10 epochs",
        ),
    )
    for specs, path, title in jobs:
        series, absent = _series(evidence_dir, specs)
        if absent:
            missing.append(f"{path.name} needs {', '.join(absent)}")
            continue
        _plot(series, path, title)
        written.append(path)
    return written, missing


def _print_discovery(rows):
    blocked = [row for row in rows if row["issues"]]
    print(f"SimCLR training configs: {len(rows)}")
    if len(rows) != EXPECTED_SIMCLR:
        print(f"Expected {EXPECTED_SIMCLR} SimCLR training configs.")
    print(f"Ready: {len(rows) - len(blocked)}")
    if not blocked:
        print("Missing checkpoints: none")
        print("Invalid configurations: none")
    for row in blocked:
        print(f"Blocked {row['name']}:")
        for issue in row["issues"]:
            print(f"  - {issue}")
    return blocked


def main():
    parser = argparse.ArgumentParser(description="Validation-only geometry from saved SimCLR checkpoints.")
    parser.add_argument("--dry-run", action="store_true", help="Check configs and checkpoints, then stop.")
    parser.add_argument("--experiment", help="Compute one experiment, for example b1_full_ntxent_t0p07.")
    args = parser.parse_args()
    rows = discover()
    if args.experiment:
        rows = [row for row in rows if row["name"] == args.experiment]
        if not rows:
            raise SystemExit(
                f"{args.experiment} is not a SimCLR training config. "
                "Linear probes and evaluation-only configs are excluded."
            )
    blocked = _print_discovery(rows if not args.experiment else discover())
    if args.experiment:
        selected = rows[0]
        if selected["issues"]:
            print(f"Blocked {selected['name']}:")
            for issue in selected["issues"]:
                print(f"  - {issue}")
            raise SystemExit(1)
    if args.dry_run:
        print("Dry run only. No geometry was computed and no result file was written.")
        if blocked or len(discover()) != EXPECTED_SIMCLR:
            raise SystemExit(1)
        return
    failures = []
    for row in rows:
        if row["issues"]:
            failures.append(row["name"])
            continue
        print(f"Computing validation geometry for {row['name']}")
        try:
            run_experiment(row)
        except Exception as exc:
            failures.append(f"{row['name']}: {exc}")
            print(f"Failed {row['name']}: {exc}")
    evidence_files = list(EVIDENCE.glob("*_geometry_val.json"))
    if evidence_files:
        summary_path, detail_path = write_tables(EVIDENCE)
        print(f"Saved {summary_path}")
        print(f"Saved {detail_path}")
        written, missing = write_comparison_plots(EVIDENCE, FIGURES)
        for path in written:
            print(f"Saved {path}")
        for item in missing:
            print(f"Plot not written: {item}")
    if failures:
        print("Evaluation failures:")
        for item in failures:
            print(f"  - {item}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
