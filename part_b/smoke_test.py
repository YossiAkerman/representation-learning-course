"""Checks for SimCLR losses, two-view batches, geometry, and the experiment matrix.

The loss and geometry checks do not download data. The split check and the
one-batch training run do. This file does not train the 12 proxy models.
"""

import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset

import config
from ablate import (
    FALLBACK_SELECTION,
    ablation_grid,
    ablation_name,
    matrix_rows,
    rank_ablations,
    write_ablation_configs,
    write_heatmap,
    write_selected_config,
)
from augmentations import (
    FULL_RECIPE,
    ContrastiveTransformations,
    build_view_transform,
    resolve_augmentations,
)
from datamodule import CIFAR100DataModule, TinyImageNetDataModule, TwoViewDataset, class_counts, verify_dataset
from evaluate import _unshuffled_loader, accuracy_from_scores, run_geometry, weighted_knn
from losses import negative_mask, nt_logistic_loss, nt_xent_loss, positive_index, triplet_loss
from metrics import alignment, collapse_std, collapse_std_per_dim, uniformity
from complete_geometry import checkpoint_issues, discover, write_comparison_plots
from model import EncoderClassifier, SimCLR, build_encoder
from search import (
    PROXY_PER_CLASS,
    _write_trial_csv,
    proxy_commands,
    proxy_experiment_name,
    proxy_grid,
    proxy_resume_plan,
    proxy_resume_stage,
    rank_trials,
    read_trial,
    setting_tag,
    winners_by_loss,
    write_batch_configs,
    write_full_configs,
    write_proxy_configs,
)


def _write_proxy_artifact(directory, spec, *, fit=True, encoder=True, knn=True, geometry=True, checkpoint=True, knn_suffix="knn_val", experiment_name=None):
    """One fake proxy experiment. knn_suffix can point at the full-run filename."""
    name = experiment_name or proxy_experiment_name(spec)
    results = directory / "results"
    checkpoint_dir = directory / "checkpoints" / name
    results.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if fit:
        payload = {
            "experiment": name,
            "model": "simclr",
            "dataset": "tinyimagenet",
            "loss_name": spec["loss_name"],
            "temperature": spec["temperature"],
            "margin": spec["margin"],
            "augmentations": list(FULL_RECIPE),
            "latent_dim": 256,
            "projector_dim": 128,
            "learning_rate": 0.001,
            "epochs": 2,
            "batch_size": 256,
            "seed": 42,
            "allow_test": False,
            "metrics": {"train_loss_epoch": 1.0},
        }
        (results / f"{name}.json").write_text(json.dumps(payload))
    if encoder:
        torch.save({"weight": torch.zeros(1)}, checkpoint_dir / "encoder.pt")
    if checkpoint:
        (checkpoint_dir / "last.ckpt").write_bytes(b"checkpoint")
    if knn:
        (results / f"{name}_{knn_suffix}.json").write_text(json.dumps({
            "experiment": name,
            "protocol": "knn",
            "dataset": "tinyimagenet",
            "split": "val",
            "top1": 0.2,
            "top5": 0.4,
        }))
    if geometry:
        (results / f"{name}_geometry_val.json").write_text(json.dumps({
            "experiment": name,
            "protocol": "geometry",
            "split": "val",
            "alignment_z": 0.1,
            "uniformity_z": -0.2,
            "collapse_std_z_mean": 0.05,
            "collapse_std_z_min": 0.01,
        }))
    return name


def check(passed, name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"PASS  {name}", flush=True)
    passed.append(name)


def _read_config(path):
    spec = importlib.util.spec_from_file_location(f"loaded.{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {key: value for key, value in vars(module).items() if key.isupper()}


def _naive_nt_xent(z1, z2, temperature):
    """Loop form of NT-Xent. The denominator is every view except the anchor."""
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    out = torch.cat([z1, z2], dim=0)
    sim = torch.mm(out, out.t()) / temperature
    n_images = z1.shape[0]
    total = sim.new_zeros(())
    for anchor in range(out.shape[0]):
        positive = int(positive_index(n_images)[anchor])
        others = [sim[anchor, column] for column in range(out.shape[0]) if column != anchor]
        if len(others) != out.shape[0] - 1 or positive == anchor:
            raise AssertionError("NT-Xent denominator dropped the wrong columns")
        total = total - sim[anchor, positive] + torch.logsumexp(torch.stack(others), dim=0)
    return total / out.shape[0]


def _assignment_nt_logistic(z1, z2, temperature):
    """One positive BCE plus the mean of the 2N-2 negative BCE terms, per anchor."""
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    views = torch.cat([z1, z2], dim=0)
    similarity = torch.mm(views, views.t())
    n_images = z1.shape[0]
    anchor_losses = []
    for anchor in range(views.shape[0]):
        positive = (anchor + n_images) % (2 * n_images)
        positive_bce = F.binary_cross_entropy_with_logits(
            similarity[anchor, positive] / temperature,
            similarity.new_tensor(1.0),
        )
        negatives = []
        for other in range(views.shape[0]):
            if other == anchor or other == positive:
                continue
            negatives.append(
                F.binary_cross_entropy_with_logits(
                    similarity[anchor, other] / temperature,
                    similarity.new_tensor(0.0),
                )
            )
        if len(negatives) != 2 * n_images - 2:
            raise AssertionError("NT-Logistic did not keep 2N-2 negatives")
        anchor_losses.append(positive_bce + torch.stack(negatives).mean())
    return torch.stack(anchor_losses).mean()


def _flat_pair_logistic(z1, z2, temperature):
    """Mean of every non-self BCE term. This is the weighting the assignment rejects."""
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    views = torch.cat([z1, z2], dim=0)
    logits = torch.mm(views, views.t()) / temperature
    n_images = z1.shape[0]
    terms = []
    for anchor in range(views.shape[0]):
        positive = (anchor + n_images) % (2 * n_images)
        for other in range(views.shape[0]):
            if other == anchor:
                continue
            target = 1.0 if other == positive else 0.0
            terms.append(F.binary_cross_entropy_with_logits(logits[anchor, other], logits.new_tensor(target)))
    return torch.stack(terms).mean()


def _hand_cosine_logistic():
    """Literal cosines for rows (1,0), (1,0), (1,0), (0,1) at temperature 1.

    Uses math.log only. It does not call the loss or binary_cross_entropy_with_logits.
    -log sigmoid(x) = softplus(-x) and -log sigmoid(-x) = softplus(x).
    """
    rows = ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0))

    def cosine(left, right):
        return rows[left][0] * rows[right][0] + rows[left][1] * rows[right][1]

    def softplus(value):
        if value >= 0:
            return value + math.log1p(math.exp(-value))
        return math.log1p(math.exp(value))

    anchor_losses = []
    for anchor in range(4):
        positive = (anchor + 2) % 4
        positive_term = softplus(-cosine(anchor, positive))
        negatives = [
            softplus(cosine(anchor, other))
            for other in range(4)
            if other != anchor and other != positive
        ]
        anchor_losses.append(positive_term + sum(negatives) / len(negatives))
    return sum(anchor_losses) / len(anchor_losses)


def _hand_cosine_triplet(z1, z2, margin):
    """Assignment triplet from explicit cosines. Does not call triplet_loss."""
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    views = torch.cat([z1, z2], dim=0)
    similarity = torch.mm(views, views.t())
    n_images = z1.shape[0]
    anchor_losses = []
    for anchor in range(views.shape[0]):
        positive = (anchor + n_images) % (2 * n_images)
        hinges = []
        for other in range(views.shape[0]):
            if other == anchor or other == positive:
                continue
            hinges.append(torch.relu(similarity[anchor, other] - similarity[anchor, positive] + margin))
        if len(hinges) != 2 * n_images - 2:
            raise AssertionError("hand triplet did not keep 2N-2 negatives")
        anchor_losses.append(torch.stack(hinges).mean())
    return torch.stack(anchor_losses).mean()


class _Images(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, index):
        return torch.rand(3, 64, 64), index % 3


class _Views(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return (torch.rand(3, 64, 64), torch.rand(3, 64, 64)), 0


def main():
    root = Path(__file__).resolve().parent
    passed = []
    check(passed, "this package is part_b", root.name == "part_b" and "part_a" not in str(config.__file__))

    fixed_z1 = torch.tensor([[1.0, 0.0], [0.2, 0.8], [0.0, 1.0]])
    fixed_z2 = torch.tensor([[0.6, 0.3], [-0.4, 0.7], [0.5, -0.2]])
    partners = positive_index(2)
    mask = negative_mask(2)
    check(passed, "positive rows are i and i+N", partners.tolist() == [2, 3, 0, 1])
    check(
        passed,
        "each anchor has 2N-2 negatives, excluding self and the positive",
        int(mask.sum()) == 8 and not bool(mask.diag().any()) and not bool(mask[torch.arange(4), partners].any()),
    )
    invalid = mask.clone()
    invalid.fill_diagonal_(True)
    check(passed, "a mask that keeps self-pairs is not N(i)", not torch.equal(mask, invalid))

    for temperature in (0.2, 0.5):
        check(
            passed,
            f"NT-Xent at temperature {temperature} matches the explicit denominator",
            torch.allclose(nt_xent_loss(fixed_z1, fixed_z2, temperature), _naive_nt_xent(fixed_z1, fixed_z2, temperature), atol=1e-5),
        )
        check(
            passed,
            f"NT-Logistic at temperature {temperature} matches the anchor weighting",
            torch.allclose(nt_logistic_loss(fixed_z1, fixed_z2, temperature), _assignment_nt_logistic(fixed_z1, fixed_z2, temperature), atol=1e-5),
        )
    hand_rows = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    hand_other = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    hand_logistic = nt_logistic_loss(hand_rows, hand_other, 1.0)
    check(
        passed,
        "the hand-computed NT-Logistic value matches the cosine formula",
        torch.allclose(hand_logistic, torch.tensor(_hand_cosine_logistic()), atol=1e-6),
    )
    check(
        passed,
        "NT-Logistic does not average the positive term with every negative",
        not torch.allclose(hand_logistic, _flat_pair_logistic(hand_rows, hand_other, 1.0)),
    )
    check(
        passed,
        "temperature scaling changes the NT-Xent value",
        not torch.allclose(nt_xent_loss(fixed_z1, fixed_z2, 0.2), nt_xent_loss(fixed_z1, fixed_z2, 0.5)),
    )
    steep = nt_xent_loss(fixed_z1, fixed_z2, 1e-6)
    check(passed, "a very small temperature still gives a finite NT-Xent", bool(torch.isfinite(steep)))

    left = fixed_z1.detach().clone().requires_grad_(True)
    right = fixed_z2.detach().clone().requires_grad_(True)
    nt_xent_loss(left, right, 0.5).backward()
    logistic_left = fixed_z1.detach().clone().requires_grad_(True)
    logistic_right = fixed_z2.detach().clone().requires_grad_(True)
    nt_logistic_loss(logistic_left, logistic_right, 0.5).backward()
    check(
        passed,
        "NT-Xent and NT-Logistic gradients are finite and reach both views",
        left.grad.abs().sum() > 0 and right.grad.abs().sum() > 0 and torch.isfinite(left.grad).all() and torch.isfinite(logistic_left.grad).all() and torch.isfinite(logistic_right.grad).all(),
    )

    # N=2. Rows are (1,0), (1,0) and (1,0), (0,1), already unit length.
    # Margin 0.5. The four anchor losses from those cosines are 0.25, 1.5, 0.25, 0.5.
    anchor = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    other = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assignment_triplet = triplet_loss(anchor, other, 0.5)
    check(passed, "the cosine margin triplet matches the independent pair loop", torch.allclose(assignment_triplet, _hand_cosine_triplet(anchor, other, 0.5), atol=1e-6))
    check(passed, "the hand-computed cosine margin triplet is 0.625", torch.allclose(assignment_triplet, torch.tensor(0.625), atol=1e-6))
    flat = torch.ones(2, 4)
    collapsed_zero = triplet_loss(flat, flat, 0.0)
    collapsed_two = triplet_loss(flat, flat, 2.0)
    check(
        passed,
        "a collapsed cosine triplet equals the margin and stays finite",
        torch.allclose(collapsed_zero, torch.tensor(0.0)) and torch.allclose(collapsed_two, torch.tensor(2.0)) and bool(torch.isfinite(assignment_triplet)),
    )
    triplet_left = anchor.detach().clone().requires_grad_(True)
    triplet_right = other.detach().clone().requires_grad_(True)
    triplet_loss(triplet_left, triplet_right, 1.0).backward()
    check(
        passed,
        "the margin triplet sends a finite gradient to both views",
        triplet_left.grad is not None and triplet_right.grad is not None and torch.isfinite(triplet_left.grad).all() and torch.isfinite(triplet_right.grad).all() and triplet_left.grad.abs().sum() > 0,
    )

    same = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    swapped_views = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    opposite = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    check(passed, "identical views have alignment 0", float(alignment(same, same)) == 0.0)
    check(passed, "orthogonal paired views have alignment 2", torch.allclose(alignment(same, swapped_views), torch.tensor(2.0)))
    check(passed, "two opposite unit vectors have uniformity -8", torch.allclose(uniformity(opposite), torch.tensor(-8.0)))
    repeated = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    batch_average = 0.5 * (uniformity(repeated) + uniformity(opposite))
    check(
        passed,
        "averaging batch uniformity is not the dataset uniformity",
        not torch.allclose(batch_average, uniformity(torch.cat([repeated, opposite]))),
    )
    mean_std, min_std = collapse_std(torch.ones(8, 16))
    spread = collapse_std_per_dim(torch.eye(4))
    spread_std, _ = collapse_std(torch.eye(4))
    check(passed, "a constant embedding has collapse std 0", float(mean_std) == 0.0 and float(min_std) == 0.0)
    check(passed, "a non-collapsed embedding has positive per-dimension std", float(spread_std) > 0.0)
    wide_z = torch.randn(12, 128)
    wide_h = torch.randn(12, 256)
    z_std = collapse_std_per_dim(wide_z)
    h_std = collapse_std_per_dim(wide_h)
    z_mean, z_min = collapse_std(wide_z)
    h_mean, h_min = collapse_std(wide_h)
    per_dim_ok = (
        tuple(z_std.shape) == (128,)
        and tuple(h_std.shape) == (256,)
        and torch.isfinite(z_std).all()
        and torch.isfinite(h_std).all()
        and float(z_std.min()) >= 0.0
        and float(h_std.min()) >= 0.0
        and torch.allclose(z_std.mean(), z_mean)
        and torch.allclose(z_std.min(), z_min)
        and torch.allclose(h_std.mean(), h_mean)
        and torch.allclose(h_std.min(), h_min)
    )
    constant = collapse_std_per_dim(torch.ones(6, 128))
    check(passed, "per-dimension std has one finite nonnegative value per coordinate", per_dim_ok)
    check(
        passed,
        "a constant embedding has a zero per-dimension std of the right length",
        tuple(constant.shape) == (128,) and torch.count_nonzero(constant) == 0,
    )

    ordered = resolve_augmentations(("blur", "crop"))
    images = torch.rand(8, 3, 64, 64)
    transform = ContrastiveTransformations(build_view_transform(FULL_RECIPE))
    first, second = transform(images[0])
    check(passed, "augmentation names stay in recipe order", ordered == ("crop", "blur"))
    check(
        passed,
        "a SimCLR view is RGB 64x64 in [0, 1]",
        tuple(first.shape) == (3, 64, 64) and float(first.min()) >= 0.0 and float(first.max()) <= 1.0 and tuple(second.shape) == first.shape,
    )

    module = TinyImageNetDataModule(
        batch_size=4,
        two_views=True,
        view_transform=ContrastiveTransformations(build_view_transform(("flip",))),
    )
    module.train_ds = _Images()
    module.val_ds = _Images()
    module.test_ds = _Images()
    train_loader = module.train_dataloader()
    (view_i, view_j), labels = next(iter(train_loader))
    clean_test, _ = next(iter(module.test_dataloader()))
    check(passed, "a contrastive training batch is two RGB views", tuple(view_i.shape) == (4, 3, 64, 64) and tuple(view_j.shape) == view_i.shape)
    check(passed, "the contrastive training loader drops the last partial batch", train_loader.drop_last and not module.val_dataloader().drop_last)
    check(passed, "the official test loader stays a single clean view", torch.is_tensor(clean_test) and clean_test.ndim == 4)

    model = SimCLR(
        learning_rate=0.001,
        latent_dim=256,
        projector_dim=128,
        temperature=0.1,
        margin=1.0,
        loss_name="nt_xent",
    )
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=1,
        limit_val_batches=1,
    )
    view_loader = DataLoader(_Views(), batch_size=4)
    trainer.fit(model, view_loader, view_loader)
    logged_keys = set(trainer.callback_metrics)
    required_logs = {"train_loss_epoch", "val_alignment_z", "val_uniformity_z", "val_collapse_std_z_mean", "val_alignment_h", "val_uniformity_h"}
    if not required_logs <= logged_keys:
        raise AssertionError(f"Missing logs {sorted(required_logs - logged_keys)}")
    finite_logs = all(torch.isfinite(trainer.callback_metrics[key]) for key in required_logs)
    check(passed, "one batch logs a finite loss and dataset-level z and h geometry", finite_logs)
    grad_model = SimCLR(0.001, 256, 128, 0.5, 1.0, "nt_xent")
    grad_loss = grad_model._loss(
        grad_model.projector(grad_model.encoder(torch.rand(4, 3, 64, 64))),
        grad_model.projector(grad_model.encoder(torch.rand(4, 3, 64, 64))),
    )
    grad_loss.backward()
    encoder_grad = grad_model.encoder[0].weight.grad
    check(passed, "the contrastive loss reaches the encoder", encoder_grad is not None and torch.isfinite(encoder_grad).all() and encoder_grad.abs().sum() > 0)
    represented = model.encoder(torch.rand(4, 3, 64, 64))
    projected = model.projector(represented)
    check(passed, "h is [B, 256] and z is [B, 128]", tuple(represented.shape) == (4, 256) and tuple(projected.shape) == (4, 128))
    encoder_file = root / "checkpoints" / "smoke_encoder.pt"
    encoder_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.encoder.state_dict(), encoder_file)
    saved = torch.load(encoder_file, map_location="cpu", weights_only=True)
    check(
        passed,
        "the encoder file matches build_encoder and omits the projector",
        set(saved) == set(build_encoder(256).state_dict()) and all("projector" not in key for key in saved),
    )
    reloaded = build_encoder(256)
    reloaded.load_state_dict(saved)
    check(passed, "the encoder file loads", torch.allclose(reloaded(torch.zeros(1, 3, 64, 64)), model.encoder(torch.zeros(1, 3, 64, 64))))

    probe = EncoderClassifier(0.001, 10, 256, encoder_file, freeze_encoder=True)
    probe.train()
    probe_loss = torch.nn.functional.cross_entropy(probe(torch.rand(2, 3, 64, 64)), torch.tensor([0, 1]))
    probe_loss.backward()
    frozen = (not probe.encoder.training) and all(parameter.grad is None for parameter in probe.encoder.parameters())
    check(passed, "a linear probe keeps the encoder frozen", frozen and probe.head.weight.grad is not None)
    encoder_file.unlink()

    bank = torch.tensor([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]])
    knn_scores = weighted_knn(torch.tensor([[1.0, 0.0]]), bank, torch.tensor([0, 0, 1]), k=1, num_classes=2)
    knn_result = accuracy_from_scores(knn_scores, torch.tensor([0]))
    check(passed, "weighted k-NN returns the nearest class", int(knn_result["predictions"][0]) == 0 and knn_result["top1"] == 1.0)

    names = write_proxy_configs(root / "configs")
    grid = proxy_grid()
    check(passed, "the proxy grid has 12 distinct runs", names == write_proxy_configs(root / "configs") and len(grid) == 12 and len({setting_tag(row["loss_name"], row["temperature"], row["margin"]) for row in grid}) == 12)
    sample = _read_config(root / "configs" / "b1_ntxent_t0p07.py")
    check(
        passed,
        "proxy runs share seed, width, batch, recipe, and two epochs",
        sample["SEED"] == 42 and sample["LATENT_DIM"] == 256 and sample["PROJECTOR_DIM"] == 128 and sample["BATCH_SIZE"] == 256 and sample["NUM_EPOCHS"] == 2 and tuple(sample["AUGMENTATIONS"]) == FULL_RECIPE and sample["LOSS_NAME"] == "nt_xent" and sample["TEMPERATURE"] == 0.07,
    )
    for name in names:
        command_text = " ".join(" ".join(command) for command in proxy_commands(name))
        if "--test" in command_text or "--split test" in command_text:
            raise AssertionError(name)
    check(passed, "proxy commands do not touch the official test split", True)
    shared_keys = (
        "MODEL", "DATASET", "LATENT_DIM", "PROJECTOR_DIM", "LEARNING_RATE",
        "BATCH_SIZE", "NUM_EPOCHS", "SEED", "AUGMENTATIONS", "PRECISION", "ALLOW_TEST",
        "PROXY_PER_CLASS", "SPLITS_DIR", "NUM_CLASSES", "VAL_PER_CLASS",
    )
    proxy_rows = [_read_config(root / "configs" / f"{name}.py") for name in names]
    shared_ok = all(
        row["ALLOW_TEST"] is False and row["NUM_EPOCHS"] == 2 and row["BATCH_SIZE"] == 256 and row["PROXY_PER_CLASS"] == 20
        for row in proxy_rows
    )
    shared_ok = shared_ok and all(all(row[key] == proxy_rows[0][key] for key in shared_keys) for row in proxy_rows)
    check(passed, "all 12 proxy configs share the 4,000-image subset and forbid the test split", len(proxy_rows) == 12 and shared_ok and PROXY_PER_CLASS == 20)

    with tempfile.TemporaryDirectory() as resume_dir_name:
        resume_dir = Path(resume_dir_name)
        sample_spec = proxy_grid()[0]
        sample_name = _write_proxy_artifact(resume_dir, sample_spec)
        done_commands = proxy_resume_plan(resume_dir, sample_name, sample_spec)
        check(passed, "a completed proxy is skipped", done_commands == [] and proxy_resume_stage(resume_dir, sample_name, sample_spec) == "done")
        partial_dir = resume_dir / "partial"
        partial_name = _write_proxy_artifact(partial_dir, sample_spec, knn=False)
        partial_commands = proxy_resume_plan(partial_dir, partial_name, sample_spec)
        check(
            passed,
            "a proxy with a valid encoder resumes at k-NN and does not retrain",
            partial_commands == [proxy_commands(partial_name)[1]] and all("test" not in command for command in partial_commands),
        )
        geometry_only = resume_dir / "geometry"
        geometry_name = _write_proxy_artifact(geometry_only, sample_spec, geometry=False)
        geometry_commands = proxy_resume_plan(geometry_only, geometry_name, sample_spec)
        check(
            passed,
            "a proxy missing only geometry does not retrain",
            len(geometry_commands) == 1 and geometry_commands[0][1] == "evaluate.py" and "geometry" in geometry_commands[0],
        )
        missing_dir = resume_dir / "missing"
        missing_name = proxy_experiment_name(sample_spec)
        missing_commands = proxy_resume_plan(missing_dir, missing_name, sample_spec)
        check(
            passed,
            "a proxy with no artifacts starts at training and stays off the test split",
            [Path(command[1]).name for command in missing_commands] == ["train.py", "evaluate.py", "evaluate.py"] and all("test" not in command for command in missing_commands),
        )
        mismatched_dir = resume_dir / "mismatched"
        mismatched_name = _write_proxy_artifact(mismatched_dir, sample_spec, knn_suffix="knn_val_f100")
        check(
            passed,
            "the full-run k-NN filename does not complete a proxy",
            proxy_resume_stage(mismatched_dir, mismatched_name, sample_spec) == "knn",
        )
        invalid_dir = resume_dir / "invalid"
        invalid_name = _write_proxy_artifact(invalid_dir, sample_spec)
        fit_path = invalid_dir / "results" / f"{invalid_name}.json"
        broken = json.loads(fit_path.read_text())
        broken["experiment"] = "other-run"
        fit_path.write_text(json.dumps(broken))
        (invalid_dir / "checkpoints" / invalid_name / "encoder.pt").write_bytes(b"not-a-state-dict")
        check(passed, "a mismatched fit summary and an unreadable encoder are not complete", proxy_resume_stage(invalid_dir, invalid_name, sample_spec) == "train")
        raised = False
        try:
            read_trial(partial_dir, partial_name, sample_spec["loss_name"], sample_spec["temperature"], sample_spec["margin"], 256, proxy=True)
        except ValueError:
            raised = True
        check(passed, "a partial proxy cannot be loaded as a finished trial", raised)
        rows = []
        for spec in proxy_grid():
            trial_dir = resume_dir / "matrix"
            _write_proxy_artifact(trial_dir, spec)
            rows.append(read_trial(trial_dir, proxy_experiment_name(spec), spec["loss_name"], spec["temperature"], spec["margin"], 256, proxy=True))
        table_path = resume_dir / "b1_trials.csv"
        _write_trial_csv(table_path, rows, {rows[0]["experiment"]})
        table = list(csv.DictReader(table_path.open()))
        check(passed, "the proxy table has 12 unique completed experiments", len(table) == 12 and len({row["experiment"] for row in table}) == 12)
    finished_spec = {"loss_name": "nt_xent", "temperature": 0.07, "margin": 1.0}
    finished_plan = proxy_resume_plan(root, "b1_ntxent_t0p07", finished_spec)
    finished_row = read_trial(root, "b1_ntxent_t0p07", "nt_xent", 0.07, 1.0, 256, proxy=True)
    check(
        passed,
        "the saved b1_ntxent_t0p07 proxy is already complete",
        finished_plan == [] and math.isclose(finished_row["knn_top1"], 0.0222, abs_tol=1e-6) and finished_row["epochs"] == 2,
    )

    b2_dir = Path(tempfile.mkdtemp(prefix="b2-smoke-"))
    b2_names = write_ablation_configs(FALLBACK_SELECTION, b2_dir)
    b2_specs = {ablation_name(row["augmentations"]): row for row in ablation_grid()}
    b2_rows = {name: _read_config(b2_dir / f"{name}.py") for name in b2_names}
    b2_ok = set(b2_names) == set(b2_specs) and len(b2_names) == 11
    kind_counts = {"single": 0, "pair": 0, "full": 0}
    for name, spec in b2_specs.items():
        row = b2_rows[name]
        kind_counts[spec["kind"]] += 1
        if tuple(row["AUGMENTATIONS"]) != tuple(spec["augmentations"]) or row["ALLOW_TEST"] is not False:
            b2_ok = False
        if row["NUM_EPOCHS"] != 2 or row["BATCH_SIZE"] != 256 or row["LOSS_NAME"] != FALLBACK_SELECTION["loss_name"]:
            b2_ok = False
        if row["PROXY_PER_CLASS"] is not None:
            b2_ok = False
        if row["LATENT_DIM"] != 256 or row["PROJECTOR_DIM"] != 128 or row["SEED"] != 42:
            b2_ok = False
    check(
        passed,
        "all 11 augmentation configs are the four singles, six pairs, and full recipe",
        b2_ok and kind_counts == {"single": 4, "pair": 6, "full": 1},
    )
    shutil.rmtree(b2_dir)
    config.load("b1_ntxent_t0p07")
    refused = False
    try:
        config.require_official_test()
    except PermissionError:
        refused = True
    config.ALLOW_TEST = True
    config.require_official_test()
    config.ALLOW_TEST = False
    check(passed, "ALLOW_TEST defaults to closed and can be opened explicitly", refused and config.ALLOW_TEST is False)
    py = sys.executable
    refused_commands = True
    for command in (
        [py, "evaluate.py", "--config", "b1_ntxent_t0p07", "--protocol", "knn", "--split", "test"],
        [py, "evaluate.py", "--config", "b1_ntxent_t0p07", "--protocol", "geometry", "--split", "test"],
        [py, "train.py", "--config", "b1_ntxent_t0p07", "--test"],
    ):
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        if result.returncode == 0 or "ALLOW_TEST" not in (result.stdout + result.stderr):
            refused_commands = False
    check(passed, "proxy configs cannot run k-NN, geometry, or probe test", refused_commands)

    tied = rank_trials([
        {"knn_top1": 0.4, "alignment": 0.2, "uniformity": -1.0},
        {"knn_top1": 0.4, "alignment": 0.2, "uniformity": -2.0},
        {"knn_top1": 0.5, "alignment": 1.0, "uniformity": 0.0},
    ])
    check(passed, "ranking uses k-NN, then alignment, then uniformity", tied[0]["knn_top1"] == 0.5 and rank_trials(tied[1:])[0]["uniformity"] == -2.0)

    fake_winners = {
        "nt_xent": {"loss_name": "nt_xent", "temperature": 0.10, "margin": 1.0},
        "nt_logistic": {"loss_name": "nt_logistic", "temperature": 0.20, "margin": 1.0},
        "triplet": {"loss_name": "triplet", "temperature": 0.10, "margin": 0.5},
    }
    follow_dir = root / "checkpoints" / "smoke_configs"
    shutil.rmtree(follow_dir, ignore_errors=True)
    full_names = write_full_configs(fake_winners, follow_dir)
    batch_names = write_batch_configs(fake_winners["nt_xent"], follow_dir)
    full_rows = [_read_config(follow_dir / f"{name}.py") for name in full_names]
    check(
        passed,
        "each loss family gets one full retrain on all 90,000 images",
        len(full_names) == 3 and all(row["PROXY_PER_CLASS"] is None and row["NUM_EPOCHS"] == 10 for row in full_rows),
    )
    batch_rows = [_read_config(follow_dir / f"{name}.py") for name in batch_names]
    check(
        passed,
        "the batch sweep adds 64, 128, and 512 on the full training split",
        len(batch_names) == 3 and {row["BATCH_SIZE"] for row in batch_rows} == {64, 128, 512} and all(row["PROXY_PER_CLASS"] is None for row in batch_rows),
    )
    batch_a = _read_config(follow_dir / f"{batch_names[0]}.py")
    batch_b = _read_config(follow_dir / f"{batch_names[1]}.py")
    changed = {key for key in batch_a if batch_a[key] != batch_b[key]}
    check(passed, "batch-sweep configs differ only by batch identity", changed <= {"EXPERIMENT_NAME", "BATCH_SIZE", "CHECKPOINT_DIR", "ENCODER_PATH"})
    probe_names = list(follow_dir.glob("probe_b1_*.py"))
    cifar_probes = list(follow_dir.glob("cifar_probe_b1_*.py"))
    check(passed, "full runs and the batch sweep each get a Tiny-ImageNet probe", len(probe_names) == 6)
    check(passed, "each full loss gets a CIFAR-100 probe", len(cifar_probes) == 3)
    probe_settings = [_read_config(path) for path in probe_names]
    check(
        passed,
        "probes share the frozen-head budget",
        all(item["MODEL"] == "linear_probe" and item["BATCH_SIZE"] == 128 and item["LEARNING_RATE"] == 0.001 and item["NUM_EPOCHS"] == 10 and item["LATENT_DIM"] == 256 for item in probe_settings),
    )
    cifar_eval = _read_config(follow_dir / "cifar_eval_b1_full_ntxent_t0p10.py")
    check(passed, "CIFAR evaluation does not train a new encoder", cifar_eval["EVAL_ONLY"] and cifar_eval["DATASET"] == "cifar100" and cifar_eval["NUM_CLASSES"] == 100)
    family = winners_by_loss([
        {"loss_name": "nt_xent", "knn_top1": 0.2, "alignment": 0.0, "uniformity": 0.0, "temperature": 0.07},
        {"loss_name": "nt_xent", "knn_top1": 0.4, "alignment": 0.0, "uniformity": 0.0, "temperature": 0.5},
        {"loss_name": "nt_logistic", "knn_top1": 0.3, "alignment": 0.0, "uniformity": 0.0, "temperature": 0.1},
        {"loss_name": "triplet", "knn_top1": 0.1, "alignment": 0.0, "uniformity": 0.0, "margin": 1.0},
    ])
    check(passed, "each loss keeps its own best temperature or margin", family["nt_xent"]["temperature"] == 0.5 and family["nt_logistic"]["temperature"] == 0.1)

    records = []
    for row in ablation_grid():
        records.append({
            "experiment": ablation_name(row["augmentations"]),
            "augmentations": row["augmentations"],
            "kind": row["kind"],
            "knn_top1": 0.2,
        })
    for record in records:
        if record["experiment"] == "b2_crop_jitter":
            record["knn_top1"] = 0.8
    table = matrix_rows(records)
    kinds = [row["kind"] for row in table]
    figure = follow_dir / "heatmap.png"
    csv_path = follow_dir / "heatmap.csv"
    write_heatmap(records, figure, csv_path)
    check(passed, "the heatmap has 4 singles, 12 symmetric pair cells, and the full recipe", kinds.count("single") == 4 and kinds.count("pair") == 12 and kinds.count("full") == 1 and figure.is_file())
    check(passed, "ablation ranking picks the best validation k-NN", rank_ablations(records)[0]["experiment"] == "b2_crop_jitter")
    selected = write_selected_config(rank_ablations(records)[0], {
        "loss_name": "nt_xent",
        "temperature": 0.1,
        "margin": 1.0,
        "batch_size": 256,
        "encoder_path": "checkpoints/b1_full_ntxent_t0p10/encoder.pt",
    }, follow_dir)
    selected_text = (follow_dir / "b2_selected.py").read_text()
    check(passed, "the winning cell is retrained with its own ops", selected["EVAL_ONLY"] is False and "crop" in selected_text and "jitter" in selected_text and "grayscale" not in selected_text)
    full_record = next(record for record in records if record["kind"] == "full")
    full_record["knn_top1"] = 0.99
    reused = write_selected_config(rank_ablations(records)[0], {
        "loss_name": "nt_xent",
        "temperature": 0.1,
        "margin": 1.0,
        "batch_size": 256,
        "encoder_path": "checkpoints/b1_full_ntxent_t0p10/encoder.pt",
    }, follow_dir)
    check(passed, "a full-recipe winner reuses the B1 encoder", reused["EVAL_ONLY"] is True and reused["ENCODER_PATH"] == "checkpoints/b1_full_ntxent_t0p10/encoder.pt")
    shutil.rmtree(follow_dir)

    datamodule = TinyImageNetDataModule()
    report = verify_dataset(datamodule)
    covered = set(datamodule.train_indices) | set(datamodule.val_indices)
    check(passed, "train size is 90000", report["train_size"] == 90000)
    check(passed, "validation size is 10000", report["val_size"] == 10000)
    check(passed, "test size is 10000", report["test_size"] == 10000)
    check(passed, "train and validation indices do not overlap", report["overlap"] == 0)
    check(passed, "train and validation partition the original training split", len(covered) == 100000)
    check(passed, "validation holds out 50 images per class", report["val_count_min"] == 50 and report["val_count_max"] == 50)
    check(passed, "training batch is RGB 64x64 in [0, 1]", report["sample_shape"][1:] == (3, 64, 64) and report["pixel_min"] >= 0.0 and report["pixel_max"] <= 1.0)

    proxy_data = TinyImageNetDataModule(batch_size=256, seed=42, proxy_per_class=20, two_views=True, view_transform=ContrastiveTransformations(build_view_transform(("flip",))))
    proxy_data.prepare_data()
    proxy_data.setup()
    proxy_again = TinyImageNetDataModule(batch_size=256, seed=42, proxy_per_class=20)
    proxy_again.setup()
    proxy_counts = class_counts(proxy_data.train_labels, 200)
    train_loader = proxy_data.train_dataloader()
    train_base = train_loader.dataset.base
    bank_loader = _unshuffled_loader(proxy_data, proxy_data.train_ds)
    proxy_train_ids = [int(index) for index in proxy_data.train_indices]
    check(
        passed,
        "the proxy training set has 4,000 unique images, 20 from each class",
        len(proxy_train_ids) == 4000 and len(set(proxy_train_ids)) == 4000 and int(proxy_counts.min()) == 20 and int(proxy_counts.max()) == 20,
    )
    check(
        passed,
        "the proxy training loader draws those 4,000 images and validation stays at 10,000",
        len(train_loader.dataset) == 4000 and list(train_base.indices) == proxy_train_ids and len(proxy_data.val_ds) == 10000 and proxy_data.val_indices == datamodule.val_indices,
    )
    check(
        passed,
        "the k-NN bank is exactly the proxy training images",
        list(bank_loader.dataset.indices) == proxy_train_ids and len(bank_loader.dataset) == 4000 and not bank_loader.drop_last,
    )
    check(
        passed,
        "every proxy config resolves the same seed-42 subset inside the 90,000",
        proxy_again.train_indices == proxy_data.train_indices and set(proxy_train_ids) <= set(datamodule.train_indices) and set(proxy_train_ids).isdisjoint(datamodule.val_indices),
    )

    cifar = CIFAR100DataModule(batch_size=32, seed=config.SEED)
    cifar.prepare_data()
    cifar.setup()
    cifar_batch, _ = next(iter(cifar.val_dataloader()))
    check(passed, "CIFAR-100 splits are 45000, 5000, and 10000", len(cifar.train_ds) == 45000 and len(cifar.val_ds) == 5000 and len(cifar.test_ds) == 10000)
    check(passed, "CIFAR-100 batch is RGB 64x64 in [0, 1]", tuple(cifar_batch.shape[1:]) == (3, 64, 64) and float(cifar_batch.min()) >= 0.0 and float(cifar_batch.max()) <= 1.0)

    historical_geometry = root / "results" / "b1_ntxent_t0p07_geometry_val.json"
    historical_bytes = historical_geometry.read_bytes() if historical_geometry.is_file() else None
    simclr_rows = discover()
    simclr_names = {row["name"] for row in simclr_rows}
    check(
        passed,
        "complete geometry keeps the 32 SimCLR runs and excludes probes and eval-only configs",
        len(simclr_rows) == 32
        and "probe_b1_batch64_ntxent_t0p07" not in simclr_names
        and "cifar_eval_b1_full_ntxent_t0p07" not in simclr_names
        and all(not row["issues"] for row in simclr_rows),
    )
    check(
        passed,
        "a linear-probe checkpoint is not a SimCLR geometry checkpoint",
        bool(checkpoint_issues(root / "checkpoints" / "probe_b1_batch64_ntxent_t0p07" / "last.ckpt"))
        and checkpoint_issues(root / "checkpoints" / "b1_full_ntxent_t0p07" / "last.ckpt") == [],
    )

    class _ValidationOnly:
        batch_size = 2

        @property
        def val_ds(self):
            return _Images()

        @property
        def test_ds(self):
            raise AssertionError("official test split")

    config.load("b1_ntxent_t0p07")
    synthetic = SimCLR(0.001, 256, 128, 0.07, 1.0, "nt_xent")
    observed = {}
    real_encode = synthetic.encode

    def _watched_encode(images):
        observed["grad_enabled"] = torch.is_grad_enabled()
        observed["training"] = synthetic.training
        return real_encode(images)

    synthetic.encode = _watched_encode
    evidence_root = Path(tempfile.mkdtemp(prefix="geometry-complete-"))
    evidence_dir = evidence_root / "geometry_complete"
    refused_test = False
    try:
        run_geometry("test", destination=evidence_dir, datamodule=_ValidationOnly(), model=synthetic)
    except PermissionError:
        refused_test = True
    payload = run_geometry(
        "val",
        destination=evidence_dir,
        datamodule=_ValidationOnly(),
        model=synthetic,
        extra={"provenance": "geometry_complete"},
    )
    written_path = evidence_dir / "b1_ntxent_t0p07_geometry_val.json"
    written = json.loads(written_path.read_text())
    for plot_name in (
        "b1_full_ntxent_t0p07",
        "b1_full_logistic_t0p07",
        "b1_full_triplet_m1p0",
        "b1_batch64_ntxent_t0p07",
        "b2_selected",
    ):
        plot_payload = dict(written)
        plot_payload["experiment"] = plot_name
        (evidence_dir / f"{plot_name}_geometry_val.json").write_text(json.dumps(plot_payload))
    plot_dir = evidence_root / "figures"
    plot_paths, plot_missing = write_comparison_plots(evidence_dir, plot_dir)
    unchanged = historical_bytes is not None and historical_geometry.read_bytes() == historical_bytes
    synthetic_ok = (
        refused_test
        and payload["split"] == "val"
        and written["provenance"] == "geometry_complete"
        and written["projection_dim"] == 128
        and written["latent_dim"] == 256
        and len(written["collapse_std_z_per_dim"]) == 128
        and len(written["collapse_std_h_per_dim"]) == 256
        and written["num_embeddings"] == len(_Images()) * 2
        and observed.get("grad_enabled") is False
        and observed.get("training") is False
        and unchanged
        and len(plot_paths) == 2
        and not plot_missing
        and all(path.is_file() and path.stat().st_size > 0 for path in plot_paths)
    )
    check(passed, "synthetic geometry stays on validation, keeps old files, and plots both widths", synthetic_ok)
    shutil.rmtree(evidence_root)

    ckpt_dir = root / "checkpoints" / "smoke"
    log_dir = root / "tb_logs" / "smoke"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    shutil.rmtree(log_dir, ignore_errors=True)
    saved_encoder = root / "checkpoints" / "b1_ntxent_t0p07" / "encoder.pt"
    saved_encoder_stat = saved_encoder.stat() if saved_encoder.is_file() else None
    subprocess.run(
        [
            sys.executable,
            "train.py",
            "--config",
            "b1_ntxent_t0p07",
            "--max-epochs",
            "1",
            "--limit-train-batches",
            "1",
            "--limit-val-batches",
            "1",
            "--ckpt-dir",
            str(ckpt_dir),
            "--log-dir",
            str(log_dir),
            "--accelerator",
            "cpu",
            "--precision",
            "32-true",
        ],
        cwd=root,
        check=True,
    )
    ckpt = ckpt_dir / "last.ckpt"
    if saved_encoder_stat is None:
        encoder_unchanged = not saved_encoder.exists()
    else:
        current_stat = saved_encoder.stat()
        encoder_unchanged = current_stat.st_size == saved_encoder_stat.st_size and current_stat.st_mtime_ns == saved_encoder_stat.st_mtime_ns
    check(passed, "train.py writes a checkpoint without replacing the experiment encoder", ckpt.is_file() and encoder_unchanged)
    shutil.rmtree(ckpt_dir)
    shutil.rmtree(log_dir)
    print(f"\n{len(passed)} checks passed.")


if __name__ == "__main__":
    main()
