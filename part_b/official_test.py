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
import shlex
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
        "B2 Full SimCLR baseline and B1 selected NT-Xent, batch 64, 10 epochs",
        "b1_batch64_ntxent_t0p07",
        "checkpoints/b1_batch64_ntxent_t0p07/encoder.pt",
        expected("nt_xent", 0.07, 1.0, 64, 10, FULL_RECIPE),
        [
            evaluation("tinyimagenet", "knn", "b1_batch64_ntxent_t0p07"),
            evaluation("tinyimagenet", "linear_probe", "probe_b1_batch64_ntxent_t0p07"),
            evaluation("cifar100", "knn", "cifar_eval_b1_batch64_ntxent_t0p07"),
            evaluation("cifar100", "linear_probe", "cifar_probe_b1_batch64_ntxent_t0p07"),
        ],
    ),
    pretrain(
        "B2 Crop Only, batch 64, 10 epochs",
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


def test_argv(config_name, protocol):
    """The process the runner starts. argv[0] is the interpreter that launched this file."""
    if protocol == "knn":
        return [sys.executable, "evaluate.py", "--config", config_name, "--protocol", "knn", "--split", "test"]
    if protocol == "linear_probe":
        return [sys.executable, "train.py", "--config", config_name, "--test"]
    raise ValueError(f"No official-test command for protocol {protocol!r}")


def shell_command(config_name, protocol):
    """Exact command. The environment variable is the opt-in; the config stays closed."""
    argv = " ".join(shlex.quote(part) for part in test_argv(config_name, protocol))
    return f"{config._OFFICIAL_TEST_ENV}=1 {argv}"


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


def output_matches_writer(config_name, protocol, declared):
    """The path evaluate.py or train.py would write, without opening the test split."""
    loaded = read_config(config_name)
    if loaded is None or loaded.get("PROXY_PER_CLASS") or loaded.get("EXPERIMENT_NAME") != config_name:
        return False
    results_dir = loaded.get("RESULTS_DIR", "results")
    if protocol == "knn":
        filename = f"{config_name}_knn_test_f100.json"
    elif protocol == "linear_probe":
        filename = f"{config_name}_test.json"
    else:
        return False
    return declared == f"{results_dir}/official_test/{filename}"


def validation_evidence():
    """The original two-epoch cells. They stay in the manifest and get no test command."""
    from ablate import ablation_grid, ablation_name

    rows = []
    for spec in ablation_grid():
        name = ablation_name(spec["augmentations"])
        fit = read_fit(name)
        loaded = read_config(name)
        issues = ["Two-epoch ablation. Validation evidence only. No official-test command."]
        encoder = f"checkpoints/{name}/encoder.pt"
        if not (ROOT / encoder).is_file():
            issues.append(f"missing encoder {encoder}")
        if fit is None:
            issues.append(f"missing results/{name}.json")
            loss_name = temperature = margin = batch_size = epochs = None
            augmentations = list(spec["augmentations"])
        else:
            loss_name = fit.get("loss_name")
            temperature = fit.get("temperature")
            margin = fit.get("margin")
            batch_size = fit.get("batch_size")
            epochs = fit.get("epochs")
            augmentations = fit.get("augmentations")
            if epochs != 2 or loss_name != "nt_xent" or temperature != 0.07 or batch_size != 64:
                issues.append("fit summary is not the two-epoch NT-Xent batch-64 run")
        if loaded is not None and fit is not None:
            if loaded.get("TEMPERATURE") != fit.get("temperature") or loaded.get("BATCH_SIZE") != fit.get("batch_size"):
                issues.append("config temperature or batch size does not match the fit summary")
            if tuple(loaded.get("AUGMENTATIONS", ())) != tuple(fit.get("augmentations", ())):
                issues.append("config augmentations do not match the fit summary")
        rows.append({
            "stage": "validation",
            "role": f"B2 two-epoch ablation {name}",
            "dataset": "tinyimagenet",
            "protocol": "validation",
            "config": name,
            "encoder": encoder,
            "probe_checkpoint": "",
            "loss_name": loss_name,
            "temperature": temperature,
            "margin": margin,
            "pretrain_batch_size": batch_size,
            "pretrain_epochs": epochs,
            "augmentations": augmentations,
            "command": "",
            "output": "",
            "ready": False,
            "issues": issues,
        })
    return rows


def probe_checkpoint_encoder(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hyperparameters = payload.get("hyper_parameters", {})
    return hyperparameters.get("encoder_path"), hyperparameters.get("freeze_encoder"), hyperparameters.get("num_classes")


def build_manifest():
    rows = []
    notes = [
        "ALLOW_TEST remains false in every config. "
        "Official test runs only when PART_B_OFFICIAL_TEST=1 is set.",
        "The 10-epoch Full SimCLR baseline is b1_batch64_ntxent_t0p07 "
        "(checkpoints/b1_batch64_ntxent_t0p07/encoder.pt). "
        "The 10-epoch Crop Only model is b2_selected "
        "(checkpoints/b2_selected/encoder.pt). "
        "Both were pretrained with NT-Xent, temperature 0.07, and batch size 64.",
        "The original 2-epoch B2 cells remain validation evidence. They are not official-test commands.",
        "The B1 batch-256 comparison is unchanged: NT-Xent, NT-Logistic, and Margin Triplet.",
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
                            if config_name == "probe_b1_batch64_ntxent_t0p07":
                                issues.append(
                                    "configs/probe_b1_batch64_ntxent_t0p07.py exists and points at the batch-64 encoder. "
                                    "The batch-256 probe is not used in its place."
                                )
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
                    if loaded.get("EXPERIMENT_NAME") != config_name:
                        issues.append(
                            f"configs/{config_name}.py writes results as {loaded.get('EXPERIMENT_NAME')!r}"
                        )
                    if fit is not None and config_name == model["pretrain_fit"]:
                        if loaded.get("BATCH_SIZE") != fit.get("batch_size") or loaded.get("TEMPERATURE") != fit.get("temperature"):
                            issues.append(
                                f"configs/{config_name}.py does not match its fit summary"
                            )
            output = "" if not config_name else output_for(config_name, spec["protocol"])
            if output:
                if output == validation_output(config_name, spec["protocol"]) or not output.startswith("results/official_test/"):
                    issues.append(f"output path {output} is not separate from validation")
                if not output_matches_writer(config_name, spec["protocol"], output):
                    issues.append(f"declared output {output} does not match the test writer")
                command = shell_command(config_name, spec["protocol"])
            ready = bool(config_name) and not spec["unsupported"] and not issues
            if spec["unsupported"] or not config_name or issues:
                command = ""
                output = "" if issues or spec["unsupported"] or not config_name else output
                ready = False
            rows.append({
                "stage": "official_test",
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
    rows.extend(validation_evidence())
    return {
        "allow_test_default": False,
        "opt_in": f"{config._OFFICIAL_TEST_ENV}=1 python official_test.py --confirm-official-test",
        "output_directory": "results/official_test",
        "notes": notes,
        "entries": rows,
    }


def print_manifest(manifest):
    official = [row for row in manifest["entries"] if row.get("stage") != "validation"]
    validation = [row for row in manifest["entries"] if row.get("stage") == "validation"]
    ready = [row for row in official if row["ready"]]
    blocked = [row for row in official if not row["ready"]]
    print(f"Ready official-test commands: {len(ready)}")
    for row in ready:
        print(f"  [{row['role']}] {row['dataset']} {row['protocol']}")
        print(f"    {row['command']}")
        print(f"    -> {row['output']}")
    print(f"\nBlocked official-test entries: {len(blocked)}")
    for row in blocked:
        print(f"  [{row['role']}] {row['dataset']} {row['protocol']}")
        for issue in row["issues"]:
            print(f"    - {issue}")
    print(f"\nValidation-stage evidence, not official-test commands: {len(validation)}")
    for row in validation:
        print(f"  {row['config']}: epochs {row['pretrain_epochs']}, batch {row['pretrain_batch_size']}, temperature {row['temperature']}")
    for note in manifest["notes"]:
        print(f"\nNote: {note}")


def check_manifest(manifest):
    """Confirm identities, output paths, and that no validation cell has a test command."""
    official = [row for row in manifest["entries"] if row.get("stage") != "validation"]
    ready = [row for row in official if row["ready"]]
    blocked = [row for row in official if not row["ready"]]
    if len(official) != 20:
        raise SystemExit(f"The official-test manifest has {len(official)} entries, not 20.")
    full_configs = {
        "b1_batch64_ntxent_t0p07",
        "cifar_eval_b1_batch64_ntxent_t0p07",
        "cifar_probe_b1_batch64_ntxent_t0p07",
        "probe_b1_batch64_ntxent_t0p07",
    }
    full = [row for row in ready if row["config"] in full_configs]
    crop = [row for row in ready if "b2_selected" in row["config"]]
    batch256 = {"b1_full_ntxent_t0p07", "b1_full_logistic_t0p07", "b1_full_triplet_m1p0"}
    covered = {row["encoder"] for row in ready if row["pretrain_batch_size"] == 256}
    if covered != {f"checkpoints/{name}/encoder.pt" for name in batch256}:
        raise SystemExit("The batch-256 NT-Xent, NT-Logistic, and Margin Triplet comparison is incomplete.")
    for row in manifest["entries"]:
        if row.get("stage") == "validation" and (row["command"] or row["ready"]):
            raise SystemExit(f"{row['config']} was given an official-test command.")
        if row["ready"]:
            if "b2_crop" in row["command"] or " b2_full " in f" {row['command']} ":
                raise SystemExit("A two-epoch ablation is still an official-test command.")
            if not output_matches_writer(row["config"], row["protocol"], row["output"]):
                raise SystemExit(f"{row['command']} does not write {row['output']}")
            argv = test_argv(row["config"], row["protocol"])
            if argv[0] != sys.executable or argv[0] in {"python", "python3"}:
                raise SystemExit(f"{row['config']} does not use the interpreter that launched official_test.py")
            expected_command = f"{config._OFFICIAL_TEST_ENV}=1 " + " ".join(shlex.quote(part) for part in argv)
            if row["command"] != expected_command:
                raise SystemExit(f"{row['config']} command does not match the runner argv")
            if row["protocol"] == "linear_probe" and "train.py" not in row["command"]:
                raise SystemExit(f"{row['config']} does not load its probe through train.py --test")
            if row["protocol"] == "knn" and "evaluate.py" not in row["command"]:
                raise SystemExit(f"{row['config']} does not use evaluate.py")
    tiny_probe = [row for row in official if row["config"] == "probe_b1_batch64_ntxent_t0p07"]
    checkpoint = ROOT / "checkpoints" / "probe_b1_batch64_ntxent_t0p07" / "last.ckpt"
    if len(tiny_probe) != 1:
        raise SystemExit("The Tiny-ImageNet probe for b1_batch64_ntxent_t0p07 is missing from the manifest.")
    present = checkpoint.is_file()
    require_tiny_probe_state(tiny_probe[0], present, blocked)
    if present:
        if blocked or len(ready) != 20 or len(full) != 4 or len(crop) != 4:
            raise SystemExit("Not every official-test entry is ready.")
        print("Tiny-ImageNet probe probe_b1_batch64_ntxent_t0p07 is ready.")
        print("Official-test entries ready: 20. Blocked official-test entries: 0.")
    print("Manifest identities and output paths match the writers.")


def require_tiny_probe_state(row, checkpoint_exists, blocked_rows=()):
    """A valid checkpoint is ready. A missing checkpoint stays blocked, with no command."""
    if not checkpoint_exists:
        if row["ready"] or row["command"] or row not in blocked_rows:
            raise SystemExit("The missing Tiny-ImageNet probe must stay blocked and have no command.")
        return
    if not row["ready"] or not row["command"] or row["issues"]:
        detail = "; ".join(row["issues"]) or "the checkpoint did not pass validation"
        raise SystemExit(f"The Tiny-ImageNet probe checkpoint exists but is not ready: {detail}")


def check_probe_gate_and_runner():
    """The missing-checkpoint gate and the runner argv, without starting a test."""
    blocked = {"ready": False, "command": "", "issues": ["missing probe checkpoint"], "config": "probe_b1_batch64_ntxent_t0p07"}
    ready = {"ready": True, "command": "present", "issues": [], "config": "probe_b1_batch64_ntxent_t0p07"}
    require_tiny_probe_state(blocked, False, [blocked])
    for row, exists in ((ready, False), (blocked, True)):
        try:
            require_tiny_probe_state(row, exists, [blocked])
        except SystemExit:
            continue
        raise SystemExit("The Tiny-ImageNet probe gate accepted the wrong state.")
    recorded = []

    def fake_run(argv, cwd=None, check=None, env=None):
        recorded.append(list(argv))

    previous = os.environ.get(config._OFFICIAL_TEST_ENV)
    os.environ[config._OFFICIAL_TEST_ENV] = "1"
    real_run = subprocess.run
    try:
        subprocess.run = fake_run
        run_ready({
            "entries": [
                {"ready": True, "protocol": "linear_probe", "config": "probe_b1_batch64_ntxent_t0p07", "role": "probe", "dataset": "tinyimagenet"},
                {"ready": False, "protocol": "knn", "config": "b2_crop", "role": "ablation", "dataset": "tinyimagenet"},
            ]
        })
    finally:
        subprocess.run = real_run
        if previous is None:
            os.environ.pop(config._OFFICIAL_TEST_ENV, None)
        else:
            os.environ[config._OFFICIAL_TEST_ENV] = previous
    expected = test_argv("probe_b1_batch64_ntxent_t0p07", "linear_probe")
    if recorded != [expected] or expected[0] != sys.executable or expected[0] in {"python", "python3"}:
        raise SystemExit("The runner did not invoke sys.executable for the probe test.")
    print(f"Runner argv starts with {sys.executable}.")


def check_probe_loads_checkpoint():
    """A probe --test call loads last.ckpt and does not call fit or the test split."""
    import train

    calls = {}

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            calls["trainer"] = True

        def test(self, model, datamodule=None, ckpt_path=None):
            calls["test"] = ckpt_path
            calls["frozen"] = bool(model.freeze_encoder) and all(
                not parameter.requires_grad for parameter in model.encoder.parameters()
            )
            calls["datamodule_setup"] = hasattr(datamodule, "setup") and datamodule.setup is None
            return []

        def fit(self, *args, **kwargs):
            raise AssertionError("train.py --test called fit")

    class SentinelData:
        setup = None

        def prepare_data(self):
            raise AssertionError("prepare_data was called")

    real_trainer = train.pl.Trainer
    real_logger = train.TensorBoardLogger
    real_data = train.build_datamodule
    real_summary = train._write_test_summary
    previous = os.environ.get(config._OFFICIAL_TEST_ENV)
    os.environ[config._OFFICIAL_TEST_ENV] = "1"
    try:
        train.pl.Trainer = FakeTrainer
        train.TensorBoardLogger = lambda *args, **kwargs: None
        train.build_datamodule = lambda: SentinelData()
        train._write_test_summary = lambda results: calls.__setitem__("summary", results)
        config.load("probe_b1_full_ntxent_t0p07")
        args = argparse.Namespace(
            test=True,
            resume=False,
            max_epochs=None,
            limit_train_batches=1.0,
            limit_val_batches=1.0,
            ckpt_dir=config.CHECKPOINT_DIR,
            log_dir=config.LOG_DIR,
            accelerator="cpu",
            precision="32-true",
        )
        train.run(args)
    finally:
        train.pl.Trainer = real_trainer
        train.TensorBoardLogger = real_logger
        train.build_datamodule = real_data
        train._write_test_summary = real_summary
        if previous is None:
            os.environ.pop(config._OFFICIAL_TEST_ENV, None)
        else:
            os.environ[config._OFFICIAL_TEST_ENV] = previous
    expected = "checkpoints/probe_b1_full_ntxent_t0p07/last.ckpt"
    loaded = Path(calls.get("test") or "")
    if loaded != Path(expected) or not (ROOT / expected).is_file() or not calls.get("frozen") or "summary" not in calls:
        raise SystemExit("train.py --test did not load the frozen probe checkpoint.")
    print(f"Probe --test loads {expected} and does not call fit.")


def check_guard():
    """Without the opt-in, evaluate.py and the runner refuse before any test command."""
    env = os.environ.copy()
    env.pop(config._OFFICIAL_TEST_ENV, None)
    result = subprocess.run(
        [sys.executable, "evaluate.py", "--config", "b1_full_ntxent_t0p07", "--protocol", "knn", "--split", "test"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    message = result.stdout + result.stderr
    if result.returncode == 0 or "ALLOW_TEST" not in message or "Saved" in message:
        raise SystemExit("evaluate.py --split test ran without the official-test opt-in.")
    previous = os.environ.pop(config._OFFICIAL_TEST_ENV, None)
    try:
        config.load("b1_full_ntxent_t0p07")
        try:
            config.require_official_test()
        except PermissionError as exc:
            if "ALLOW_TEST" not in str(exc):
                raise SystemExit("The test guard does not report that ALLOW_TEST is false.")
        else:
            raise SystemExit("require_official_test() allowed a closed config.")
        try:
            run_ready({"entries": []})
        except SystemExit as exc:
            if "Refusing to evaluate" not in str(exc):
                raise
        else:
            raise SystemExit("The runner did not refuse a request without the opt-in.")
    finally:
        if previous is not None:
            os.environ[config._OFFICIAL_TEST_ENV] = previous
    print("Official test stays closed without PART_B_OFFICIAL_TEST=1.")


def run_ready(manifest):
    if os.environ.get(config._OFFICIAL_TEST_ENV) != "1":
        raise SystemExit(
            "Refusing to evaluate. Set PART_B_OFFICIAL_TEST=1 and pass --confirm-official-test."
        )
    for row in manifest["entries"]:
        if not row["ready"]:
            print(f"Skipping {row['role']} {row['dataset']} {row['protocol']}")
            continue
        argv = test_argv(row["config"], row["protocol"])
        if argv[0] != sys.executable:
            raise SystemExit("Refusing to evaluate with an interpreter other than sys.executable.")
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
        check_manifest(manifest)
        check_probe_gate_and_runner()
        check_probe_loads_checkpoint()
        check_guard()
        print("\nNo official test was run.")
        return
    run_ready(manifest)


if __name__ == "__main__":
    main()
