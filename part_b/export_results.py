"""Export the saved Part B scores. This does not train or evaluate.

    python export_results.py

Rows come from result JSON. A metric cell is left blank when that file does
not contain it. Official test files are included only when they already exist.
results/geometry_complete/ is a later measurement and is not mixed into these
tables. Historical geometry stays in the geometry columns of these summaries.
"""

import csv
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"

COLUMNS = [
    "experiment",
    "loss_name",
    "temperature",
    "margin",
    "batch_size",
    "epochs",
    "augmentations",
    "dataset",
    "split",
    "result_set",
    "protocol",
    "top1",
    "top5",
    "alignment_z",
    "uniformity_z",
    "collapse_std_z_mean",
    "collapse_std_z_min",
    "alignment_h",
    "uniformity_h",
    "collapse_std_h_mean",
    "collapse_std_h_min",
    "source_file",
    "notes",
]

GEOMETRY_FIELDS = (
    "alignment_z",
    "uniformity_z",
    "collapse_std_z_mean",
    "collapse_std_z_min",
    "alignment_h",
    "uniformity_h",
    "collapse_std_h_mean",
    "collapse_std_h_min",
)


def read_config(path):
    spec = importlib.util.spec_from_file_location(f"report.{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {key: getattr(module, key) for key in dir(module) if key.isupper()}


def read_json(path):
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"malformed JSON ({exc.__class__.__name__})"
    if not isinstance(payload, dict):
        return None, "malformed JSON (not an object)"
    return payload, ""


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".12g")
    return value


def blank_row():
    return {column: "" for column in COLUMNS}


def group_of(name):
    if name.startswith("cifar_"):
        return "cifar"
    if name.startswith("b2_") or name.startswith("probe_b2_"):
        return "b2"
    if name.startswith("b1_") or name.startswith("probe_b1_"):
        return "b1"
    return ""


def knn_filename(config, split):
    name = config["EXPERIMENT_NAME"]
    if config.get("PROXY_PER_CLASS"):
        if split != "val":
            return f"{name}_knn_{split}.json"
        return f"{name}_knn_val.json"
    fraction = int(round(float(config.get("LABEL_FRACTION", 1.0)) * 100))
    return f"{name}_knn_{split}_f{fraction}.json"


def expected_files(config):
    name = config["EXPERIMENT_NAME"]
    if config.get("MODEL") == "linear_probe":
        return [f"{name}.json"]
    if config.get("EVAL_ONLY"):
        return [knn_filename(config, "val")]
    return [f"{name}.json", knn_filename(config, "val"), f"{name}_geometry_val.json"]


def augmentations_of(value):
    if not value:
        return ""
    if isinstance(value, str):
        return value
    return "+".join(str(part) for part in value)


def identity(config, fit):
    """Hyperparameters from the fit summary, otherwise from the config."""
    source = fit or {}
    config = config or {}
    notes = []
    fields = {
        "loss_name": ("loss_name", "LOSS_NAME"),
        "temperature": ("temperature", "TEMPERATURE"),
        "margin": ("margin", "MARGIN"),
        "batch_size": ("batch_size", "BATCH_SIZE"),
        "epochs": ("epochs", "NUM_EPOCHS"),
        "dataset": ("dataset", "DATASET"),
    }
    row = blank_row()
    row["experiment"] = source.get("experiment") or config.get("EXPERIMENT_NAME", "")
    for column, (fit_key, config_key) in fields.items():
        if fit_key in source:
            row[column] = cell(source.get(fit_key))
            config_value = config.get(config_key)
            if config_value is not None and cell(config_value) != row[column]:
                notes.append(f"config {config_key}={config_value!r} differs from the fit summary")
        elif config_key in config:
            row[column] = cell(config.get(config_key))
    if "augmentations" in source:
        row["augmentations"] = augmentations_of(source.get("augmentations"))
    elif "AUGMENTATIONS" in config:
        row["augmentations"] = augmentations_of(config.get("AUGMENTATIONS"))
    row["notes"] = "; ".join(notes)
    return row


def add_note(row, text):
    row["notes"] = "; ".join(part for part in (row.get("notes", ""), text) if part)


def measurement_row(base, payload, source_name, protocol, split):
    row = dict(base)
    row["protocol"] = protocol
    row["split"] = split
    row["result_set"] = "official_test" if str(source_name).startswith("official_test/") else "validation"
    row["source_file"] = source_name
    if payload.get("dataset") and row["dataset"] and payload.get("dataset") != row["dataset"]:
        add_note(row, f"file dataset is {payload.get('dataset')}")
        row["dataset"] = payload.get("dataset")
    elif payload.get("dataset") and not row["dataset"]:
        row["dataset"] = payload.get("dataset")
    return row


def rows_from_knn(base, payload, source_name):
    problems = []
    split = payload.get("split")
    if split not in {"val", "test"}:
        return [], [f"{source_name}: missing or unknown split; k-NN scores were not exported"]
    row = measurement_row(base, payload, source_name, payload.get("protocol") or "knn", split)
    if row["protocol"] != "knn":
        problems.append(f"{source_name}: protocol is {row['protocol']!r}, expected knn")
    for column in ("top1", "top5"):
        number = finite(payload.get(column))
        if number is None:
            problems.append(f"{source_name}: {column} is missing or not finite")
        else:
            row[column] = cell(number)
    return [row], problems


def rows_from_geometry(base, payload, source_name):
    problems = []
    split = payload.get("split")
    if split not in {"val", "test"}:
        return [], [f"{source_name}: missing or unknown split; geometry was not exported"]
    row = measurement_row(base, payload, source_name, "geometry", split)
    present = False
    for column in GEOMETRY_FIELDS:
        number = finite(payload.get(column))
        if number is None:
            problems.append(f"{source_name}: {column} is missing or not finite")
        else:
            row[column] = cell(number)
            present = True
    if not present:
        return [], problems
    return [row], problems


def rows_from_probe(base, payload, source_name):
    """Probe accuracy from the split named in the file. Training accuracy is not copied."""
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return [], [f"{source_name}: probe fit summary has no metrics object"]
    split = payload.get("split") if payload.get("split") in {"val", "test"} else "val"
    prefix = "test" if split == "test" else "val"
    row = measurement_row(base, payload, source_name, "linear_probe", split)
    problems = []
    mapping = {"top1": f"{prefix}_accuracy", "top5": f"{prefix}_top5"}
    present = False
    for column, key in mapping.items():
        number = finite(metrics.get(key))
        if number is None:
            problems.append(f"{source_name}: {key} is missing or not finite")
        else:
            row[column] = cell(number)
            present = True
    if not present:
        return [], problems
    return [row], problems


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_table(path, csv_top1, json_top1, label):
    if csv_top1 is None or json_top1 is None:
        return ""
    if not math.isclose(csv_top1, json_top1, rel_tol=0, abs_tol=1e-8):
        return f"{label} top-1 {csv_top1} differs from the JSON value {json_top1}"
    return ""


def main():
    configs = {path.stem: read_config(path) for path in sorted(CONFIGS.glob("*.py"))}
    fit_payloads = {}
    gaps = []

    for name, config in configs.items():
        for filename in expected_files(config):
            if not (RESULTS / filename).is_file():
                gaps.append(f"missing {filename}")

    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "b1_selected.json":
            continue
        payload, problem = read_json(path)
        if problem:
            gaps.append(f"{path.name}: {problem}")
            continue
        experiment = payload.get("experiment")
        if path.stem == experiment and "metrics" in payload and "protocol" not in payload:
            fit_payloads[experiment] = payload

    grouped = {"b1": [], "b2": [], "cifar": []}
    seen_sources = set()

    def consume(filename, parser):
        path = RESULTS / filename
        if not path.is_file() or filename in seen_sources:
            return
        seen_sources.add(filename)
        payload, problem = read_json(path)
        if problem:
            return
        if payload.get("provenance") == "geometry_complete":
            gaps.append(f"{filename}: skipped; geometry_complete evidence is not a historical geometry file")
            return
        experiment = payload.get("experiment") or ""
        config = configs.get(experiment, {})
        base = identity(config, fit_payloads.get(experiment))
        if not base["experiment"]:
            base["experiment"] = experiment
        rows, problems = parser(base, payload, filename)
        gaps.extend(problems)
        group = group_of(base["experiment"])
        if not group:
            gaps.append(f"{filename}: experiment {experiment!r} is outside B1, B2, and CIFAR")
            return
        grouped[group].extend(rows)

    for experiment, payload in fit_payloads.items():
        if payload.get("model") == "linear_probe":
            consume(f"{experiment}.json", rows_from_probe)

    for path in sorted(RESULTS.glob("*_knn_*.json")):
        consume(path.name, rows_from_knn)
    for path in sorted(RESULTS.glob("*_geometry_*.json")):
        consume(path.name, rows_from_geometry)
    for path in sorted(RESULTS.glob("*_test.json")):
        consume(path.name, rows_from_knn)
    official_dir = RESULTS / "official_test"
    if official_dir.is_dir():
        for path in sorted(official_dir.glob("*.json")):
            relative = str(path.relative_to(RESULTS))
            if "_knn_" in path.name:
                consume(relative, rows_from_knn)
            elif "_geometry_" in path.name:
                consume(relative, rows_from_geometry)
            elif path.name.endswith("_test.json"):
                consume(relative, rows_from_probe)

    trials_path = RESULTS / "b1_trials.csv"
    if trials_path.is_file():
        for record in csv.DictReader(trials_path.open()):
            experiment = record.get("experiment", "")
            number = finite(record.get("knn_top1"))
            matched = [
                row for row in grouped["b1"]
                if row["experiment"] == experiment and row["protocol"] == "knn" and row["split"] == "val"
            ]
            if not matched:
                gaps.append(f"b1_trials.csv lists {experiment}, but no validation k-NN JSON was exported")
                continue
            note = check_table(trials_path, number, finite(matched[0]["top1"]), "b1_trials.csv")
            if note:
                add_note(matched[0], note)
                gaps.append(f"{experiment}: {note}")
    else:
        gaps.append("missing b1_trials.csv")

    heatmap_path = RESULTS / "b2_heatmap.csv"
    if heatmap_path.is_file():
        seen_heatmap = set()
        for record in csv.DictReader(heatmap_path.open()):
            experiment = record.get("experiment", "")
            if experiment in seen_heatmap:
                continue
            seen_heatmap.add(experiment)
            number = finite(record.get("knn_top1"))
            matched = [
                row for row in grouped["b2"]
                if row["experiment"] == experiment and row["protocol"] == "knn" and row["split"] == "val"
            ]
            if not matched:
                gaps.append(f"b2_heatmap.csv lists {experiment}, but no validation k-NN JSON was exported")
                continue
            note = check_table(heatmap_path, number, finite(matched[0]["top1"]), "b2_heatmap.csv")
            if note:
                add_note(matched[0], note)
                gaps.append(f"{experiment}: {note}")
    else:
        gaps.append("missing b2_heatmap.csv")

    test_rows = [row for rows in grouped.values() for row in rows if row["split"] == "test"]
    if not test_rows:
        gaps.append("no official test result files are on disk")

    destinations = {
        "b1": RESULTS / "b1_final_summary.csv",
        "b2": RESULTS / "b2_final_summary.csv",
        "cifar": RESULTS / "cifar_transfer_summary.csv",
    }
    for group, path in destinations.items():
        rows = sorted(grouped[group], key=lambda row: (row["experiment"], row["protocol"], row["split"]))
        write_table(path, rows)
        print(f"Saved {path} ({len(rows)} rows)")

    print(f"\n{len(gaps)} missing or malformed items:")
    for item in gaps:
        print(f"  {item}")


if __name__ == "__main__":
    main()
