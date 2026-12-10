"""Fixed official-test protocol. This file does not evaluate unless asked.

    python official_test.py
        Check the manifest, print the commands, and stop.

    PART_B_OFFICIAL_TEST=1 python official_test.py --confirm-official-test
        Run only the entries whose encoder and probe checkpoint are already on disk.

ALLOW_TEST stays false in every config. The environment variable is the opt-in.
Test scores are written under results/official_test/, not beside the validation files.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

import config

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"
MANIFEST_PATH = ROOT / "official_test_manifest.json"
FULL_RECIPE = ["crop", "flip", "jitter", "grayscale", "blur"]
CROP_ONLY = ["crop"]


def read_config(name):
    path = CONFIGS / f"{name}.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"official.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {key: getattr(module, key) for key in dir(module) if key.isupper()}


def read_fit(name):
    path = RESULTS / f"{name}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    return payload if isinstance(payload, dict) else None


def evaluation(dataset, protocol, config_name, unsupported=None):
    return {
        "dataset": dataset,
        "protocol": protocol,
        "config": config_name,
        "unsupported": unsupported,
    }


def pretrain(role, fit_name, encoder, expected, evaluations):
    return {
        "role": role,
        "pretrain_fit": fit_name,
        "encoder": encoder,
        "expected_pretrain": expected,
        "evaluations": evaluations,
    }


def expected(loss_name, temperature, margin, batch_size, epochs, augmentations):
    return {
        "loss_name": loss_name,
        "temperature": temperature,
        "margin": margin,
        "batch_size": batch_size,
        "epochs": epochs,
        "augmentations": augmentations,
        "dataset": "tinyimagenet",
        "model": "simclr",
    }


PROTOCOL = [
    pretrain(
        "B1 NT-Xent, batch 256",
        "b1_full_ntxent_t0p07",
        "checkpoints/b1_full_ntxent_t0p07/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 256, 10, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b1_full_ntxent_t0p07"),
            evaluation("tinyimagenet", "linear_probe", "probe_b1_full_ntxent_t0p07"),
            evaluation("cifar100", "knn", "cifar_eval_b1_full_ntxent_t0p07"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b1_full_ntxent_t0p07"),
        ],
    ),
    pretrain(
        "B1 NT-Logistic, batch 256",
        "b1_full_logistic_t0p07",
        "checkpoints/b1_full_logistic_t0p07/encoder.pt",
        expected("nt_logistic", 0.07, 1.0, 256, 10, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b1_full_logistic_t0p07"),
            evaluation("tinyimagenet", "linear_probe", "probe_b1_full_logistic_t0p07"),
            evaluation("cifar100", "knn", "cifar_eval_b1_full_logistic_t0p07"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b1_full_logistic_t0p07"),
        ],
    ),
    pretrain(
        "B1 Margin Triplet, batch 256",
        "b1_full_triplet_m1p0",
        "checkpoints/b1_full_triplet_m1p0/encoder.pt",
        expected("triplet", 0.1, 1.0, 256, 10, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b1_full_triplet_m1p0"),
            evaluation("tinyimagenet", "linear_probe", "probe_b1_full_triplet_m1p0"),
            evaluation("cifar100", "knn", "cifar_eval_b1_full_triplet_m1p0"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b1_full_triplet_m1p0"),
        ],
    ),
    pretrain(
        "B1 selected NT-Xent, batch 64",
        "b1_batch64_ntxent_t0p07",
        "checkpoints/b1_batch64_ntxent_t0p07/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 64, 10, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b1_batch64_ntxent_t0p07"),
            evaluation(
                "tinyimagenet",
                "linear_probe",
                None,
                "No Tiny-ImageNet probe checkpoint exists for b1_batch64_ntxent_t0p07. "
                "The batch-256 probe is not used in its place.",
            ),
            evaluation("cifar100", "knn", "cifar_eval_b1_batch64_ntxent_t0p07"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b1_batch64_ntxent_t0p07"),
        ],
    ),
    pretrain(
        "B2 Crop Only, batch 64, 2 epochs",
        "b2_crop",
        "checkpoints/b2_crop/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 64, 2, CROP_ONLY),
        [
            evaluation("tinyimagenet", "knn", "b2_crop"),
            evaluation(
                "tinyimagenet",
                "linear_probe",
                None,
                "No Tiny-ImageNet linear probe was trained for b2_crop.",
            ),
            evaluation(
                "cifar100",
                "knn",
                None,
                "No CIFAR-100 k-NN config exists for b2_crop. cifar_eval_b2_selected points at the 10-epoch crop encoder and is not substituted.",
            ),
            evaluation(
                "cifar100",
                "linear_probe",
                None,
                "No CIFAR-100 linear probe was trained for b2_crop.",
            ),
        ],
    ),
    pretrain(
        "B2 Full SimCLR, batch 64, 2 epochs",
        "b2_full",
        "checkpoints/b2_full/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 64, 2, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b2_full"),
            evaluation(
                "tinyimagenet",
                "linear_probe",
                None,
                "No Tiny-ImageNet linear probe was trained for b2_full.",
            ),
            evaluation(
                "cifar100",
                "knn",
                None,
                "No CIFAR-100 k-NN config exists for b2_full. The batch-64 NT-Xent CIFAR config belongs to the 10-epoch B1 model and is not substituted.",
            ),
            evaluation(
                "cifar100",
                "linear_probe",
                None,
                "No CIFAR-100 linear probe was trained for b2_full.",
            ),
        ],
    ),
    pretrain(
        "B2 Crop Only retrain, batch 64, 10 epochs",
        "b2_selected",
        "checkpoints/b2_selected/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 64, 10, CROP_ONLY),
        [
            evaluation("tinyimagenet", "knn", "b2_selected"),
            evaluation("tinyimagenet", "linear_probe", "probe_b2_selected"),
            evaluation("cifar100", "knn", "cifar_eval_b2_selected"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b2_selected"),
        ],
    ),
]


def shell_command(config_name, protocol):
    """Exact command. The environment variable is the opt-in; the config stays closed."""
    if protocol == "knn":
        script = f"evaluate.py --config {config_name} --protocol knn --split test"
    else:
        script = f"train.py --config {config_name} --test"
    return f"{config._OFFICIAL_TEST_ENV}=1 python {script}"


def output_for(config_name, protocol):
    if protocol == "knn":
        name = f"{config_name}_knn_test_f100.json"
    else:
        name = f"{config_name}_test.json"
    return f"results/official_test/{name}"


def validation_output(config_name, protocol):
    if protocol == "knn":
        return f"results/{config_name}_knn_val_f100.json"
    return f"results/{config_name}.json"


def probe_checkpoint_encoder(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hyperparameters = payload.get("hyper_parameters", {})
    return hyperparameters.get("encoder_path"), hyperparameters.get("freeze_encoder"), hyperparameters.get("num_classes")


def build_manifest():
    rows = []
    notes = [
        "ALLOW_TEST remains false in every config. "
        "Official test runs only when PART_B_OFFICIAL_TEST=1 is set.",
        "The 2-epoch B2 crop and full models are the matched batch-64 pair. "
        "b2_selected is a separate 10-epoch crop retrain. "
        "No 10-epoch full-recipe B2 model was trained.",
        "configs/b2_crop.py and configs/b2_full.py still say temperature 0.1 and batch 256. "
        "Their fit summaries record temperature 0.07 and batch 64. "
        "k-NN loads the saved encoder and does not use the stale config values.",
    ]
    for model in PROTOCOL:
        fit = read_fit(model["pretrain_fit"])
        pretrain_issues = []
        if fit is None:
            pretrain_issues.append(f"missing results/{model['pretrain_fit']}.json")
        else:
            for key, value in model["expected_pretrain"].items():
                if fit.get(key) != value:
                    pretrain_issues.append(
                        f"results/{model['pretrain_fit']}.json {key} is {fit.get(key)!r}, manifest expects {value!r}"
                    )
        encoder = ROOT / model["encoder"]
        if not encoder.is_file() or encoder.stat().st_size == 0:
            pretrain_issues.append(f"missing encoder {model['encoder']}")
        for spec in model["evaluations"]:
            issues = list(pretrain_issues)
            config_name = spec["config"]
            command = ""
            probe_checkpoint = ""
            if spec["unsupported"]:
                issues.append(spec["unsupported"])
            elif config_name is None:
                issues.append("no configuration was provided")
            else:
                loaded = read_config(config_name)
                if loaded is None:
                    issues.append(f"missing configs/{config_name}.py")
                else:
                    if loaded.get("ALLOW_TEST") is not False:
                        issues.append(f"configs/{config_name}.py has ALLOW_TEST set; the default must stay closed")
                    referenced = loaded.get("PRETRAINED_ENCODER") or loaded.get("ENCODER_PATH")
                    if referenced != model["encoder"]:
                        issues.append(
                            f"configs/{config_name}.py references {referenced}, not {model['encoder']}"
                        )
                    if loaded.get("DATASET") != spec["dataset"]:
                        issues.append(
                            f"configs/{config_name}.py dataset is {loaded.get('DATASET')!r}, not {spec['dataset']}"
                        )
                    if spec["protocol"] == "linear_probe":
                        if loaded.get("MODEL") != "linear_probe":
                            issues.append(f"configs/{config_name}.py is not a linear probe")
                        checkpoint = Path(loaded.get("CHECKPOINT_DIR", "")) / "last.ckpt"
                        probe_checkpoint = str(checkpoint)
                        if not checkpoint.is_file():
                            issues.append(f"missing probe checkpoint {checkpoint}")
                        else:
                            saved_encoder, frozen, classes = probe_checkpoint_encoder(ROOT / checkpoint)
                            if saved_encoder != model["encoder"]:
                                issues.append(
                                    f"{checkpoint} was trained from {saved_encoder}, not {model['encoder']}"
                                )
                            if frozen is not True:
                                issues.append(f"{checkpoint} is not a frozen encoder probe")
                            expected_classes = 200 if spec["dataset"] == "tinyimagenet" else 100
                            if classes != expected_classes:
                                issues.append(
                                    f"{checkpoint} has {classes} classes, {spec['dataset']} requires {expected_classes}"
                                )
                    elif loaded.get("MODEL") not in {"simclr", "linear_probe"}:
                        issues.append(f"configs/{config_name}.py cannot run weighted k-NN")
                    if config_name in {"b2_crop", "b2_full"} and fit is not None:
                        if loaded.get("BATCH_SIZE") != fit.get("batch_size") or loaded.get("TEMPERATURE") != fit.get("temperature"):
                            issues.append(
                                f"configs/{config_name}.py says batch {loaded.get('BATCH_SIZE')} and "
                                f"temperature {loaded.get('TEMPERATURE')}; the fit summary says batch "
                                f"{fit.get('batch_size')} and temperature {fit.get('temperature')}. "
                                "The saved encoder is still the file this entry loads."
                            )
            output = "" if config_name is None else output_for(config_name, spec["protocol"])
            if output:
                if output == validation_output(config_name, spec["protocol"]) or "/official_test/" not in output:
                    issues.append(f"output path {output} is not separate from validation")
                command = shell_command(config_name, spec["protocol"])
            # The stale B2 config note is not a missing model. Every other issue blocks the command.
            ready = config_name is not None and not spec["unsupported"] and not any(
                item for item in issues if "says batch" not in item
            )
            if spec["unsupported"] or config_name is None:
                command = ""
                ready = False
            rows.append({
                "role": model["role"],
                "dataset": spec["dataset"],
                "protocol": spec["protocol"],
                "config": config_name or "",
                "encoder": model["encoder"],
                "probe_checkpoint": probe_checkpoint,
                "loss_name": model["expected_pretrain"]["loss_name"],
                "temperature": model["expected_pretrain"]["temperature"],
                "margin": model["expected_pretrain"]["margin"],
                "pretrain_batch_size": model["expected_pretrain"]["batch_size"],
                "pretrain_epochs": model["expected_pretrain"]["epochs"],
                "augmentations": model["expected_pretrain"]["augmentations"],
                "command": command if ready else "",
                "output": output if ready else "",
                "ready": ready,
                "issues": issues,
            })
    return {
        "allow_test_default": False,
        "opt_in": f"{config._OFFICIAL_TEST_ENV}=1 python official_test.py --confirm-official-test",
        "output_directory": "results/official_test",
        "notes": notes,
        "entries": rows,
    }


def print_manifest(manifest):
    ready = [row for row in manifest["entries"] if row["ready"]]
    blocked = [row for row in manifest["entries"] if not row["ready"]]
    print(f"Ready official-test commands: {len(ready)}")
    for row in ready:
        print(f"  [{row['role']}] {row['dataset']} {row['protocol']}")
        print(f"    {row['command']}")
        print(f"    -> {row['output']}")
    print(f"\nUnsupported or blocked entries: {len(blocked)}")
    for row in blocked:
        print(f"  [{row['role']}] {row['dataset']} {row['protocol']}")
        for issue in row["issues"]:
            print(f"    - {issue}")
    for note in manifest["notes"]:
        print(f"\nNote: {note}")


def run_ready(manifest):
    if os.environ.get(config._OFFICIAL_TEST_ENV) != "1":
        raise SystemExit(
            "Refusing to evaluate. Set PART_B_OFFICIAL_TEST=1 and pass --confirm-official-test."
        )
    for row in manifest["entries"]:
        if not row["ready"]:
            print(f"Skipping {row['role']} {row['dataset']} {row['protocol']}")
            continue
        if row["protocol"] == "knn":
            argv = [sys.executable, "evaluate.py", "--config", row["config"], "--protocol", "knn", "--split", "test"]
        else:
            argv = [sys.executable, "train.py", "--config", row["config"], "--test"]
        print("Running", " ".join(argv))
        subprocess.run(argv, cwd=ROOT, check=True, env=os.environ.copy())


def main():
    parser = argparse.ArgumentParser(description="Validate or run the fixed official-test manifest.")
    parser.add_argument(
        "--confirm-official-test",
        action="store_true",
        help="Run the ready test commands. Requires PART_B_OFFICIAL_TEST=1. Omit this to validate only.",
    )
    args = parser.parse_args()
    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MANIFEST_PATH}")
    print_manifest(manifest)
    if not args.confirm_official_test:
        print("\nNo official test was run.")
        return
    run_ready(manifest)


if __name__ == "__main__":
    main()
