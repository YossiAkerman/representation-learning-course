"""B2 augmentation ablation and the pairwise k-NN heatmap.

The 11 runs use the loss, temperature or margin, and batch size in
results/b1_selected.json. `--configs-only` can write the matrix before that
file exists, marked as a fallback, and it does not train. The default command
trains the 11 runs, writes the heatmap, and writes the 10-epoch config for
the winning cell. A full-recipe winner reuses the B1 encoder instead.
"""

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from augmentations import CANDIDATES, FULL_RECIPE, resolve_augmentations
from search import (
    FULL_EPOCHS,
    PROBE_BATCH,
    PROBE_LR,
    experiment_settings,
    proxy_commands,
    write_config,
)

FALLBACK_SELECTION = {
    "loss_name": "nt_xent",
    "temperature": 0.1,
    "margin": 1.0,
    "batch_size": 256,
    "experiment": "b1_full_ntxent_t0p10",
    "encoder_path": "checkpoints/b1_full_ntxent_t0p10/encoder.pt",
    "source": "fallback_until_b1_selected",
}


def ablation_grid():
    """Four singles, six pairs, and the original SimCLR recipe."""
    rows = []
    for name in CANDIDATES:
        rows.append({"augmentations": (name,), "kind": "single"})
    for left, right in itertools.combinations(CANDIDATES, 2):
        rows.append({"augmentations": resolve_augmentations((left, right)), "kind": "pair"})
    rows.append({"augmentations": FULL_RECIPE, "kind": "full"})
    return rows


def ablation_name(names):
    names = resolve_augmentations(names)
    if names == FULL_RECIPE:
        return "b2_full"
    return "b2_" + "_".join(names)


def load_selection(path, allow_fallback):
    path = Path(path)
    if path.is_file():
        record = json.loads(path.read_text())
        record["source"] = record.get("source", "b1_selected")
        return record
    if allow_fallback:
        return dict(FALLBACK_SELECTION)
    raise FileNotFoundError(
        f"No selection at {path}. Finish B1 and run python search.py --select before the ablation."
    )


def write_ablation_configs(selection, directory):
    directory = Path(directory)
    names = []
    for row in ablation_grid():
        name = ablation_name(row["augmentations"])
        values = experiment_settings(
            EXPERIMENT_NAME=name,
            MODEL="simclr",
            DATASET="tinyimagenet",
            NUM_CLASSES=200,
            LOSS_NAME=selection["loss_name"],
            TEMPERATURE=selection["temperature"],
            MARGIN=selection["margin"],
            AUGMENTATIONS=row["augmentations"],
            SELECTION_SOURCE=selection["source"],
            BATCH_SIZE=int(selection["batch_size"]),
            NUM_EPOCHS=2,
            LEARNING_RATE=0.001,
            EVAL_ONLY=False,
            PRETRAINED_ENCODER=None,
        )
        write_config(
            directory / f"{name}.py",
            values,
            "B2 ablation cell. Two epochs. "
            f"Loss settings source: {selection['source']}.",
        )
        names.append(name)
    return names


def rank_ablations(records):
    """Best validation k-NN. A tie prefers the recipe with more ops, then the name."""
    return sorted(
        records,
        key=lambda row: (-row["knn_top1"], -len(tuple(row["augmentations"])), row["experiment"]),
    )


def matrix_rows(records):
    """Symmetric 4x4 cells plus one row for the full SimCLR recipe."""
    by_ops = {tuple(record["augmentations"]): record for record in records}
    rows = []
    for left in CANDIDATES:
        for right in CANDIDATES:
            ops = resolve_augmentations((left, right))
            record = by_ops[ops]
            kind = "single" if left == right else "pair"
            rows.append({
                "experiment": record["experiment"],
                "row": left,
                "column": right,
                "augmentations": "+".join(ops),
                "knn_top1": record["knn_top1"],
                "kind": kind,
            })
    full = by_ops[FULL_RECIPE]
    rows.append({
        "experiment": full["experiment"],
        "row": "full",
        "column": "full",
        "augmentations": "+".join(FULL_RECIPE),
        "knn_top1": full["knn_top1"],
        "kind": "full",
    })
    return rows


def write_heatmap(records, figure_path, csv_path):
    """Write the symmetric score table and a figure with a separate full-recipe bar."""
    table = matrix_rows(records)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["experiment", "row", "column", "augmentations", "knn_top1", "kind"],
        )
        writer.writeheader()
        writer.writerows(table)

    scores = [[0.0 for _ in CANDIDATES] for _ in CANDIDATES]
    for row in table:
        if row["kind"] == "full":
            continue
        scores[CANDIDATES.index(row["row"])][CANDIDATES.index(row["column"])] = 100 * row["knn_top1"]
    full_percent = 100 * next(row["knn_top1"] for row in table if row["kind"] == "full")

    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1.3, 0.7]})
    image = axes[0].imshow(scores, cmap="viridis")
    axes[0].set_xticks(range(len(CANDIDATES)), CANDIDATES)
    axes[0].set_yticks(range(len(CANDIDATES)), CANDIDATES)
    axes[0].set_title("Pairwise validation k-NN Top-1")
    for row_index, row_name in enumerate(CANDIDATES):
        for column_index, _ in enumerate(CANDIDATES):
            axes[0].text(column_index, row_index, f"{scores[row_index][column_index]:.1f}", ha="center", va="center", color="black")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)
    axes[1].bar(["full recipe"], [full_percent], color="#2a6f97")
    axes[1].set_ylabel("Validation k-NN Top-1 (%)")
    axes[1].set_title("Original SimCLR recipe")
    peak = max([full_percent, max(cell for row in scores for cell in row), 1.0])
    axes[1].set_ylim(0, peak * 1.15)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return table


def write_selected_config(winner, selection, directory):
    """Ten-epoch config for the winning cell, or a pointer at the B1 encoder."""
    directory = Path(directory)
    name = "b2_selected"
    if winner["kind"] == "full":
        values = experiment_settings(
            EXPERIMENT_NAME=name,
            MODEL="simclr",
            DATASET="tinyimagenet",
            NUM_CLASSES=200,
            LOSS_NAME=selection["loss_name"],
            TEMPERATURE=selection["temperature"],
            MARGIN=selection["margin"],
            AUGMENTATIONS=FULL_RECIPE,
            SELECTION_SOURCE="b2_reuses_b1",
            BATCH_SIZE=int(selection["batch_size"]),
            NUM_EPOCHS=FULL_EPOCHS,
            PRETRAINED_ENCODER=selection["encoder_path"],
            ENCODER_PATH=selection["encoder_path"],
            EVAL_ONLY=True,
        )
        comment = "The full recipe won the ablation. This file reuses the B1 encoder and does not train."
        encoder = selection["encoder_path"]
    else:
        values = experiment_settings(
            EXPERIMENT_NAME=name,
            MODEL="simclr",
            DATASET="tinyimagenet",
            NUM_CLASSES=200,
            LOSS_NAME=selection["loss_name"],
            TEMPERATURE=selection["temperature"],
            MARGIN=selection["margin"],
            AUGMENTATIONS=tuple(winner["augmentations"]),
            SELECTION_SOURCE="b2_selected",
            BATCH_SIZE=int(selection["batch_size"]),
            NUM_EPOCHS=FULL_EPOCHS,
            LEARNING_RATE=0.001,
            EVAL_ONLY=False,
            PRETRAINED_ENCODER=None,
        )
        comment = "Ten-epoch retrain of the winning augmentation cell on the full training split."
        encoder = values["ENCODER_PATH"]
    write_config(directory / f"{name}.py", values, comment)
    _write_probe(directory, encoder, selection, winner, "tinyimagenet", 200)
    _write_probe(directory, encoder, selection, winner, "cifar100", 100)
    _write_cifar_eval(directory, encoder, selection, winner)
    return values


def _write_probe(directory, encoder, selection, winner, dataset, num_classes):
    prefix = "" if dataset == "tinyimagenet" else "cifar_"
    name = f"{prefix}probe_b2_selected"
    values = experiment_settings(
        EXPERIMENT_NAME=name,
        MODEL="linear_probe",
        DATASET=dataset,
        NUM_CLASSES=num_classes,
        LOSS_NAME=selection["loss_name"],
        TEMPERATURE=selection["temperature"],
        MARGIN=selection["margin"],
        AUGMENTATIONS=tuple(winner["augmentations"]),
        SELECTION_SOURCE="b2_probe",
        BATCH_SIZE=PROBE_BATCH,
        NUM_EPOCHS=FULL_EPOCHS,
        LEARNING_RATE=PROBE_LR,
        PRETRAINED_ENCODER=encoder,
        ENCODER_PATH=encoder,
        EVAL_ONLY=False,
    )
    write_config(
        directory / f"{name}.py",
        values,
        "Frozen linear probe of the selected B2 encoder.",
    )


def _write_cifar_eval(directory, encoder, selection, winner):
    values = experiment_settings(
        EXPERIMENT_NAME="cifar_eval_b2_selected",
        MODEL="simclr",
        DATASET="cifar100",
        NUM_CLASSES=100,
        LOSS_NAME=selection["loss_name"],
        TEMPERATURE=selection["temperature"],
        MARGIN=selection["margin"],
        AUGMENTATIONS=tuple(winner["augmentations"]),
        SELECTION_SOURCE="b2_cifar_eval",
        BATCH_SIZE=PROBE_BATCH,
        NUM_EPOCHS=0,
        PRETRAINED_ENCODER=encoder,
        ENCODER_PATH=encoder,
        EVAL_ONLY=True,
    )
    write_config(
        directory / f"cifar_eval_b2_selected.py",
        values,
        "CIFAR-100 k-NN of the selected B2 encoder. This file does not train.",
    )


def _records_from_results(root, names):
    records = []
    missing = []
    grid = {ablation_name(row["augmentations"]): row for row in ablation_grid()}
    for name in names:
        path = Path(root) / "results" / f"{name}_knn_val_f100.json"
        if not path.is_file():
            missing.append(name)
            continue
        knn = json.loads(path.read_text())
        spec = grid[name]
        records.append({
            "experiment": name,
            "augmentations": spec["augmentations"],
            "kind": spec["kind"],
            "knn_top1": knn["top1"],
        })
    if missing:
        raise FileNotFoundError("Missing validation k-NN for: " + ", ".join(missing))
    return records


def train_ablation(root, selection):
    root = Path(root)
    names = write_ablation_configs(selection, root / "configs")
    for name in names:
        for command in proxy_commands(name, geometry=False):
            subprocess.run(command, cwd=root, check=True)
    records = _records_from_results(root, names)
    write_heatmap(
        records,
        root / "figures" / "b2_augmentation_heatmap.png",
        root / "results" / "b2_heatmap.csv",
    )
    winner = rank_ablations(records)[0]
    write_selected_config(winner, selection, root / "configs")
    print(f"Best cell {winner['experiment']} knn {winner['knn_top1']:.4f}")
    if winner["kind"] == "full":
        print("The full recipe won. configs/b2_selected.py reuses the B1 encoder.")
    else:
        print("Train it with: python train.py --config b2_selected")
    print("Then probe with: python train.py --config probe_b2_selected")
    print("CIFAR-100 probe: python train.py --config cifar_probe_b2_selected")
    print("Official test, after those probes: python train.py --config probe_b2_selected --test")
    print("and: python evaluate.py --config cifar_eval_b2_selected --protocol knn --split test")
    return winner


def main():
    parser = argparse.ArgumentParser(description="Train the B2 augmentation matrix and write its heatmap.")
    parser.add_argument("--configs-only", action="store_true", help="Write the 11 configs and stop.")
    parser.add_argument("--heatmap-only", action="store_true", help="Rebuild the heatmap from saved k-NN JSON.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    selection_path = root / "results" / "b1_selected.json"
    if args.configs_only:
        selection = load_selection(selection_path, allow_fallback=True)
        names = write_ablation_configs(selection, root / "configs")
        print(f"Wrote {len(names)} ablation configs from {selection['source']}.")
        return
    selection = load_selection(selection_path, allow_fallback=False)
    if args.heatmap_only:
        names = [ablation_name(row["augmentations"]) for row in ablation_grid()]
        records = _records_from_results(root, names)
        write_heatmap(
            records,
            root / "figures" / "b2_augmentation_heatmap.png",
            root / "results" / "b2_heatmap.csv",
        )
        print("Wrote results/b2_heatmap.csv and figures/b2_augmentation_heatmap.png")
        return
    train_ablation(root, selection)


if __name__ == "__main__":
    main()
