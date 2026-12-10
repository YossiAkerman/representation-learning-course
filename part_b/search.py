"""B1 contrastive matrix: three losses, then a batch-size sweep.

Running this file trains the 12 proxy models. Importing it does not.
`--configs-only` writes the proxy files and stops. A proxy that already has a
valid fit summary, encoder, validation k-NN file, and validation geometry file
is skipped. A partial proxy continues at the first missing stage. After the
three full retrains have validation k-NN and geometry files, `--batch-sweep`
writes the other batch sizes. `--select` records the winner in
results/b1_selected.json.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

from augmentations import FULL_RECIPE

TEMPERATURES = (0.07, 0.1, 0.2, 0.5)
MARGINS = (0.2, 0.5, 1.0, 2.0)
COMPARE_BATCH = 256
SWEEP_BATCHES = (64, 128, 512)
PROBE_BATCH = 128
PROBE_LR = 0.001
PROXY_EPOCHS = 2
PROXY_PER_CLASS = 20
FULL_EPOCHS = 10

_BASE = {
    "EXPERIMENT_NAME": "b1_ntxent_t0p07",
    "MODEL": "simclr",
    "DATASET": "tinyimagenet",
    "DATASET_NAME": "zh-plus/tiny-imagenet",
    "LATENT_DIM": 256,
    "PROJECTOR_DIM": 128,
    "LOSS_NAME": "nt_xent",
    "TEMPERATURE": 0.07,
    "MARGIN": 1.0,
    "AUGMENTATIONS": FULL_RECIPE,
    "SELECTION_SOURCE": "b1_proxy",
    "LEARNING_RATE": 0.001,
    "BATCH_SIZE": COMPARE_BATCH,
    "NUM_EPOCHS": PROXY_EPOCHS,
    "SEED": 42,
    "NUM_CLASSES": 200,
    "VAL_PER_CLASS": 50,
    "NUM_WORKERS": 0,
    "LABEL_FRACTION": 1.0,
    "PROXY_PER_CLASS": None,
    "DATA_DIR": "dataset/",
    "SPLITS_DIR": "splits",
    "ACCELERATOR": "auto",
    "DEVICES": 1,
    "PRECISION": "16-mixed",
    "CHECKPOINT_DIR": "checkpoints/b1_ntxent_t0p07",
    "ENCODER_PATH": "checkpoints/b1_ntxent_t0p07/encoder.pt",
    "PRETRAINED_ENCODER": None,
    "LOG_DIR": "tb_logs",
    "RESULTS_DIR": "results",
    "FIGURES_DIR": "figures",
    "KNN_K": 20,
    "EVAL_ONLY": False,
    # Official test stays closed until a selected final config sets this true.
    "ALLOW_TEST": False,
}


def setting_tag(loss_name, temperature, margin):
    """Stable filename stem for one loss and its hyperparameter."""
    if loss_name == "triplet":
        return "triplet_m" + f"{float(margin):.1f}".replace(".", "p")
    short = {"nt_xent": "ntxent", "nt_logistic": "logistic"}[loss_name]
    return short + "_t" + f"{float(temperature):.2f}".replace(".", "p")


def proxy_grid():
    """Four temperatures for each softmax-style loss, and four triplet margins."""
    rows = []
    for loss_name in ("nt_xent", "nt_logistic"):
        for temperature in TEMPERATURES:
            rows.append({
                "loss_name": loss_name,
                "temperature": temperature,
                "margin": 1.0,
            })
    for margin in MARGINS:
        rows.append({
            "loss_name": "triplet",
            "temperature": 0.1,
            "margin": margin,
        })
    return rows


def rank_trials(rows):
    """Best validation k-NN, then lower alignment, then lower uniformity."""
    return sorted(rows, key=lambda row: (-row["knn_top1"], row["alignment"], row["uniformity"]))


def winners_by_loss(rows):
    """The selected hyperparameter inside each loss family."""
    winners = {}
    for loss_name in ("nt_xent", "nt_logistic", "triplet"):
        group = [row for row in rows if row["loss_name"] == loss_name]
        if not group:
            raise ValueError(f"No trials for loss {loss_name}.")
        winners[loss_name] = rank_trials(group)[0]
    return winners


def experiment_settings(**overrides):
    values = dict(_BASE)
    values.update(overrides)
    name = values["EXPERIMENT_NAME"]
    if "CHECKPOINT_DIR" not in overrides:
        values["CHECKPOINT_DIR"] = f"checkpoints/{name}"
    if "ENCODER_PATH" not in overrides:
        values["ENCODER_PATH"] = f"checkpoints/{name}/encoder.pt"
    return values


def render_config(values, comment):
    """One assignment per line, in a stable order."""
    lines = [f"# {comment}", ""]
    written = set()
    for key in _BASE:
        if key in values:
            lines.append(f"{key} = {values[key]!r}")
            written.add(key)
    for key, value in values.items():
        if key not in written:
            lines.append(f"{key} = {value!r}")
    return "\n".join(lines) + "\n"


def write_config(path, values, comment):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_config(values, comment))


def _pretrain_values(name, loss_name, temperature, margin, epochs, batch_size, comment_source, proxy_per_class):
    """proxy_per_class is 20 on a B1 proxy and None on a full retrain."""
    return experiment_settings(
        EXPERIMENT_NAME=name,
        MODEL="simclr",
        DATASET="tinyimagenet",
        NUM_CLASSES=200,
        LOSS_NAME=loss_name,
        TEMPERATURE=temperature,
        MARGIN=margin,
        AUGMENTATIONS=FULL_RECIPE,
        SELECTION_SOURCE=comment_source,
        BATCH_SIZE=batch_size,
        NUM_EPOCHS=epochs,
        LEARNING_RATE=0.001,
        EVAL_ONLY=False,
        PRETRAINED_ENCODER=None,
        PROXY_PER_CLASS=proxy_per_class,
    )


def write_proxy_configs(directory):
    """Twelve two-epoch configs. The batch and the recipe stay fixed."""
    directory = Path(directory)
    written = []
    for row in proxy_grid():
        tag = setting_tag(row["loss_name"], row["temperature"], row["margin"])
        name = f"b1_{tag}"
        values = _pretrain_values(
            name,
            row["loss_name"],
            row["temperature"],
            row["margin"],
            PROXY_EPOCHS,
            COMPARE_BATCH,
            "b1_proxy",
            PROXY_PER_CLASS,
        )
        write_config(
            directory / f"{name}.py",
            values,
            "B1 proxy. Two epochs on 20 Tiny-ImageNet images per class "
            "(4,000 training images, seed 42), batch 256, full SimCLR recipe. "
            "Validation stays the 10,000-image holdout. "
            "Validation k-NN picks the temperature or margin inside this loss.",
        )
        written.append(name)
    return written


def write_full_configs(winners, directory):
    """Ten-epoch retrain, Tiny-ImageNet probe, and CIFAR-100 probe for each loss."""
    directory = Path(directory)
    names = []
    for loss_name, row in winners.items():
        tag = setting_tag(loss_name, row["temperature"], row["margin"])
        name = f"b1_full_{tag}"
        values = _pretrain_values(
            name,
            loss_name,
            row["temperature"],
            row["margin"],
            FULL_EPOCHS,
            COMPARE_BATCH,
            "b1_full",
            None,
        )
        write_config(
            directory / f"{name}.py",
            values,
            "B1 full retrain of the proxy winner for this loss. Ten epochs, batch 256.",
        )
        _write_probe(directory, name, values, "tinyimagenet", 200)
        _write_probe(directory, name, values, "cifar100", 100)
        _write_cifar_eval(directory, name, values)
        names.append(name)
    return names


def write_batch_configs(winner, directory):
    """Same loss and hyperparameter as the winning full run, at the other batch sizes."""
    directory = Path(directory)
    names = []
    tag = setting_tag(winner["loss_name"], winner["temperature"], winner["margin"])
    for batch_size in SWEEP_BATCHES:
        name = f"b1_batch{batch_size}_{tag}"
        values = _pretrain_values(
            name,
            winner["loss_name"],
            winner["temperature"],
            winner["margin"],
            FULL_EPOCHS,
            batch_size,
            "b1_batch",
            None,
        )
        write_config(
            directory / f"{name}.py",
            values,
            "B1 batch-size sweep. Only BATCH_SIZE changes relative to the winning full run.",
        )
        _write_probe(directory, name, values, "tinyimagenet", 200)
        names.append(name)
    return names


def _write_probe(directory, pretrain_name, pretrain, dataset, num_classes):
    prefix = "" if dataset == "tinyimagenet" else "cifar_"
    name = f"{prefix}probe_{pretrain_name}"
    encoder = pretrain["ENCODER_PATH"]
    comment = (
        "Frozen linear probe. LOSS_NAME records which encoder was loaded. "
        "The probe itself is cross-entropy on clean images."
    )
    values = experiment_settings(
        EXPERIMENT_NAME=name,
        MODEL="linear_probe",
        DATASET=dataset,
        NUM_CLASSES=num_classes,
        LOSS_NAME=pretrain["LOSS_NAME"],
        TEMPERATURE=pretrain["TEMPERATURE"],
        MARGIN=pretrain["MARGIN"],
        AUGMENTATIONS=pretrain["AUGMENTATIONS"],
        SELECTION_SOURCE="b1_probe",
        BATCH_SIZE=PROBE_BATCH,
        NUM_EPOCHS=FULL_EPOCHS,
        LEARNING_RATE=PROBE_LR,
        LABEL_FRACTION=1.0,
        PRETRAINED_ENCODER=encoder,
        ENCODER_PATH=encoder,
        EVAL_ONLY=False,
    )
    write_config(directory / f"{name}.py", values, comment)


def _write_cifar_eval(directory, pretrain_name, pretrain):
    """k-NN on CIFAR-100 loads the Tiny-ImageNet encoder and does not train."""
    name = f"cifar_eval_{pretrain_name}"
    values = experiment_settings(
        EXPERIMENT_NAME=name,
        MODEL="simclr",
        DATASET="cifar100",
        NUM_CLASSES=100,
        LOSS_NAME=pretrain["LOSS_NAME"],
        TEMPERATURE=pretrain["TEMPERATURE"],
        MARGIN=pretrain["MARGIN"],
        AUGMENTATIONS=pretrain["AUGMENTATIONS"],
        SELECTION_SOURCE="b1_cifar_eval",
        BATCH_SIZE=PROBE_BATCH,
        NUM_EPOCHS=0,
        PRETRAINED_ENCODER=pretrain["ENCODER_PATH"],
        ENCODER_PATH=pretrain["ENCODER_PATH"],
        EVAL_ONLY=True,
    )
    write_config(
        directory / f"{name}.py",
        values,
        "CIFAR-100 evaluation of a Tiny-ImageNet encoder. train.py refuses this file.",
    )


def selection_record(winner, source):
    tag = setting_tag(winner["loss_name"], winner["temperature"], winner["margin"])
    experiment = winner.get("experiment")
    if experiment is None:
        experiment = f"b1_full_{tag}" if int(winner["batch_size"]) == COMPARE_BATCH else f"b1_batch{int(winner['batch_size'])}_{tag}"
    encoder = winner.get("encoder_path", f"checkpoints/{experiment}/encoder.pt")
    return {
        "loss_name": winner["loss_name"],
        "temperature": winner["temperature"],
        "margin": winner["margin"],
        "batch_size": int(winner["batch_size"]),
        "experiment": experiment,
        "encoder_path": encoder,
        "knn_top1": winner["knn_top1"],
        "alignment": winner["alignment"],
        "uniformity": winner["uniformity"],
        "source": source,
    }


def write_selection(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def proxy_commands(name, geometry=True):
    """Train and score validation only. The official test split is not in this list."""
    commands = [
        [sys.executable, "train.py", "--config", name],
        [sys.executable, "evaluate.py", "--config", name, "--protocol", "knn", "--split", "val"],
    ]
    if geometry:
        commands.append(
            [sys.executable, "evaluate.py", "--config", name, "--protocol", "geometry", "--split", "val"]
        )
    return commands


def proxy_experiment_name(spec):
    """Config stem for one row of the 12-run proxy grid."""
    tag = setting_tag(spec["loss_name"], spec["temperature"], spec["margin"])
    return f"b1_{tag}"


def proxy_artifact_paths(root, name):
    """Files that make one proxy experiment complete.

    A proxy k-NN file is results/<name>_knn_val.json. The full-run name
    results/<name>_knn_val_f100.json is a different artifact and does not
    count. last.ckpt is required only when geometry still has to be computed,
    because that score uses the projector, which encoder.pt does not contain.
    """
    root = Path(root)
    return {
        "fit": root / "results" / f"{name}.json",
        "encoder": root / "checkpoints" / name / "encoder.pt",
        "checkpoint": root / "checkpoints" / name / "last.ckpt",
        "knn": root / "results" / f"{name}_knn_val.json",
        "geometry": root / "results" / f"{name}_geometry_val.json",
    }


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _fit_valid(payload, name, spec):
    """The fit summary belongs to this proxy and used its hyperparameters."""
    if payload is None:
        return False
    temperature = _finite_number(payload.get("temperature"))
    margin = _finite_number(payload.get("margin"))
    learning_rate = _finite_number(payload.get("learning_rate"))
    if temperature is None or margin is None or learning_rate is None:
        return False
    return (
        payload.get("experiment") == name
        and payload.get("model") == "simclr"
        and payload.get("dataset") == "tinyimagenet"
        and payload.get("loss_name") == spec["loss_name"]
        and math.isclose(temperature, float(spec["temperature"]), abs_tol=1e-6)
        and math.isclose(margin, float(spec["margin"]), abs_tol=1e-6)
        and payload.get("epochs") == PROXY_EPOCHS
        and payload.get("batch_size") == COMPARE_BATCH
        and payload.get("seed") == 42
        and payload.get("allow_test") is False
        and payload.get("latent_dim") == 256
        and payload.get("projector_dim") == 128
        and math.isclose(learning_rate, 0.001, abs_tol=1e-9)
        and list(payload.get("augmentations") or []) == list(FULL_RECIPE)
        and isinstance(payload.get("metrics"), dict)
    )


def _encoder_valid(path):
    """A non-empty tensor state dict. A partial or unreadable file is not an encoder."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    return isinstance(state, dict) and bool(state) and all(torch.is_tensor(value) for value in state.values())


def _knn_valid(payload, name):
    top1 = None if payload is None else _finite_number(payload.get("top1"))
    top5 = None if payload is None else _finite_number(payload.get("top5"))
    return (
        payload is not None
        and payload.get("experiment") == name
        and payload.get("protocol") == "knn"
        and payload.get("dataset") == "tinyimagenet"
        and payload.get("split") == "val"
        and top1 is not None
        and top5 is not None
    )


def _geometry_valid(payload, name):
    if payload is None:
        return False
    scores = [
        _finite_number(payload.get(key))
        for key in ("alignment_z", "uniformity_z", "collapse_std_z_mean", "collapse_std_z_min")
    ]
    return (
        payload.get("experiment") == name
        and payload.get("protocol") == "geometry"
        and payload.get("split") == "val"
        and all(score is not None for score in scores)
    )


def _reject_test_commands(commands):
    for command in commands:
        if "--test" in command or "--split" in command and "test" in command:
            raise RuntimeError(f"Refusing a test-split command: {command}")


def proxy_resume_plan(root, name, spec):
    """Commands left to run. An empty list means every required artifact is valid.

    Training is repeated only when the fit summary or encoder is invalid, or
    when geometry still needs the projector checkpoint and that file is gone.
    A valid encoder is not retrained just to fill in k-NN or geometry.
    """
    paths = proxy_artifact_paths(root, name)
    trained = _fit_valid(_read_json(paths["fit"]), name, spec) and _encoder_valid(paths["encoder"])
    knn_ok = _knn_valid(_read_json(paths["knn"]), name)
    geometry_ok = _geometry_valid(_read_json(paths["geometry"]), name)
    if trained and knn_ok and geometry_ok:
        return []
    if not trained or (not geometry_ok and not paths["checkpoint"].is_file()):
        commands = proxy_commands(name)
        _reject_test_commands(commands)
        return commands
    _, knn_command, geometry_command = proxy_commands(name)
    commands = []
    if not knn_ok:
        commands.append(knn_command)
    if not geometry_ok:
        commands.append(geometry_command)
    _reject_test_commands(commands)
    return commands


def proxy_resume_stage(root, name, spec):
    """First stage that still has to run: train, knn, geometry, or done."""
    commands = proxy_resume_plan(root, name, spec)
    if not commands:
        return "done"
    if Path(commands[0][1]).name == "train.py":
        return "train"
    if "knn" in commands[0]:
        return "knn"
    return "geometry"


def read_trial(root, name, loss_name, temperature, margin, batch_size, proxy=False):
    """Load one finished run.

    Proxy runs are read from results/<name>_knn_val.json. Full runs and the
    batch sweep are read from results/<name>_knn_val_f100.json. A proxy row is
    returned only when the fit, encoder, k-NN, and geometry files all validate.
    """
    root = Path(root)
    if proxy:
        spec = {"loss_name": loss_name, "temperature": temperature, "margin": margin}
        if proxy_resume_plan(root, name, spec):
            raise ValueError(f"{name} is not a completed proxy experiment.")
        knn_path = proxy_artifact_paths(root, name)["knn"]
    else:
        knn_path = root / "results" / f"{name}_knn_val_f100.json"
    fit = json.loads((root / "results" / f"{name}.json").read_text())
    knn = json.loads(knn_path.read_text())
    geometry = json.loads((root / "results" / f"{name}_geometry_val.json").read_text())
    return {
        "experiment": name,
        "loss_name": loss_name,
        "temperature": temperature,
        "margin": margin,
        "batch_size": batch_size,
        "epochs": fit["epochs"],
        "knn_top1": knn["top1"],
        "knn_top5": knn["top5"],
        "alignment": geometry["alignment_z"],
        "uniformity": geometry["uniformity_z"],
        "collapse_std_mean": geometry["collapse_std_z_mean"],
        "collapse_std_min": geometry["collapse_std_z_min"],
        "encoder_path": f"checkpoints/{name}/encoder.pt",
    }


def _write_trial_csv(path, rows, selected_names):
    fieldnames = [
        "experiment",
        "loss_name",
        "temperature",
        "margin",
        "batch_size",
        "epochs",
        "knn_top1",
        "knn_top5",
        "alignment",
        "uniformity",
        "collapse_std_mean",
        "collapse_std_min",
        "selected_in_family",
        "selected_overall",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = rank_trials(rows)[0]["experiment"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rank_trials(rows):
            writer.writerow({
                **{key: row[key] for key in fieldnames if key in row},
                "selected_in_family": int(row["experiment"] in selected_names),
                "selected_overall": int(row["experiment"] == overall),
            })


def _run_commands(root, name, commands=None):
    for command in proxy_commands(name) if commands is None else commands:
        _reject_test_commands([command])
        subprocess.run(command, cwd=root, check=True)


def train_proxies(root):
    """Train the 12 proxies, skipping a run whose four artifacts are already valid."""
    root = Path(root)
    write_proxy_configs(root / "configs")
    if len(proxy_grid()) != 12:
        raise RuntimeError("The proxy grid must stay the original 12 runs.")
    rows = []
    for spec in proxy_grid():
        name = proxy_experiment_name(spec)
        commands = proxy_resume_plan(root, name, spec)
        if commands:
            print(f"Resuming {name} from {Path(commands[0][1]).name} {' '.join(commands[0][2:])}")
            _run_commands(root, name, commands)
        else:
            print(f"Skipping {name}; its fit, encoder, validation k-NN, and geometry files are valid.")
        rows.append(read_trial(
            root,
            name,
            spec["loss_name"],
            spec["temperature"],
            spec["margin"],
            COMPARE_BATCH,
            proxy=True,
        ))
    if len(rows) != 12 or len({row["experiment"] for row in rows}) != 12:
        raise RuntimeError("The proxy table needs 12 unique completed experiments.")
    winners = winners_by_loss(rows)
    _write_trial_csv(
        root / "results" / "b1_trials.csv",
        rows,
        {row["experiment"] for row in winners.values()},
    )
    write_full_configs(winners, root / "configs")
    print("Wrote results/b1_trials.csv and the three full retrain configs.")
    for loss_name, row in winners.items():
        print(f"  {loss_name}: {row['experiment']} knn {row['knn_top1']:.4f}")
    return winners


def _full_name(row):
    tag = setting_tag(row["loss_name"], row["temperature"], row["margin"])
    return f"b1_full_{tag}"


def batch_sweep_from_results(root):
    """Read the three full-run scores and write the 64, 128, and 512 configs."""
    root = Path(root)
    table = list(csv.DictReader((root / "results" / "b1_trials.csv").open()))
    winners = winners_by_loss([
        {
            **row,
            "temperature": float(row["temperature"]),
            "margin": float(row["margin"]),
            "batch_size": int(float(row["batch_size"])),
            "knn_top1": float(row["knn_top1"]),
            "alignment": float(row["alignment"]),
            "uniformity": float(row["uniformity"]),
        }
        for row in table
        if int(row["selected_in_family"]) == 1
    ])
    full_rows = []
    for row in winners.values():
        name = _full_name(row)
        full_rows.append(read_trial(
            root,
            name,
            row["loss_name"],
            float(row["temperature"]),
            float(row["margin"]),
            COMPARE_BATCH,
        ))
    best = rank_trials(full_rows)[0]
    write_batch_configs(best, root / "configs")
    print(f"Batch sweep follows {best['experiment']}.")
    return best


def select_from_results(root):
    """Pick the best completed batch, including the batch-256 full run."""
    root = Path(root)
    best_full = batch_sweep_from_results(root)
    tag = setting_tag(best_full["loss_name"], best_full["temperature"], best_full["margin"])
    candidates = [best_full]
    for batch_size in SWEEP_BATCHES:
        name = f"b1_batch{batch_size}_{tag}"
        path = root / "results" / f"{name}_knn_val_f100.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path.name}. Train {name} and run validation k-NN and geometry before --select."
            )
        candidates.append(read_trial(
            root,
            name,
            best_full["loss_name"],
            best_full["temperature"],
            best_full["margin"],
            batch_size,
        ))
    winner = rank_trials(candidates)[0]
    record = selection_record(winner, "b1_batch_sweep")
    write_selection(root / "results" / "b1_selected.json", record)
    print(f"Selected {record['experiment']} batch {record['batch_size']} -> results/b1_selected.json")
    return record


def main():
    parser = argparse.ArgumentParser(description="Write and, unless --configs-only, train the B1 proxy matrix.")
    parser.add_argument("--configs-only", action="store_true", help="Write the 12 proxy configs and stop.")
    parser.add_argument("--batch-sweep", action="store_true", help="Write batch 64, 128, and 512 configs from the full runs.")
    parser.add_argument("--select", action="store_true", help="Write results/b1_selected.json from the finished sweep.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.configs_only:
        names = write_proxy_configs(root / "configs")
        print(f"Wrote {len(names)} proxy configs.")
        return
    if args.select:
        select_from_results(root)
        return
    if args.batch_sweep:
        batch_sweep_from_results(root)
        return
    train_proxies(root)


if __name__ == "__main__":
    main()
