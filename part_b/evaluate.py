"""k-NN and geometry for a saved encoder. This does not train.

k-NN uses clean images, cosine similarity of L2-normalized h, k = 20, and
votes weighted by cosine values clamped at 0. The bank is the labeled
training set after the proxy subset, so a B1 proxy bank is those 4,000
images and a full run uses all 90,000. Geometry loads last.ckpt so the
projection head is available. encoder.pt does not contain that head.
Alignment pairs the two augmented views. Uniformity and the per-dimension
standard deviation use both of those views after L2 normalization.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config
from augmentations import ContrastiveTransformations, build_view_transform
from datamodule import TwoViewDataset
from metrics import alignment, collapse_std_per_dim, uniformity
from model import SimCLR, build_encoder
from train import build_datamodule


def l2_normalize(vectors):
    """Unit-length rows, so a dot product is cosine similarity."""
    return torch.nn.functional.normalize(vectors.float(), dim=-1)


def weighted_knn(query, bank, bank_labels, k, num_classes, chunk=256):
    """Cosine k-NN with similarity-weighted votes.

    Weights are the top-k cosine values clamped at 0, so a negative neighbor
    cannot cast a negative vote. Similarity is computed in chunks.
    """
    query = l2_normalize(query)
    bank = l2_normalize(bank)
    bank_labels = bank_labels.long()
    k = min(k, bank.shape[0])
    votes = []
    for start in range(0, query.shape[0], chunk):
        similarity = query[start:start + chunk] @ bank.T
        top_similarity, top_index = similarity.topk(k, dim=1)
        weights = top_similarity.clamp(min=0)
        labels = bank_labels[top_index]
        vote = similarity.new_zeros(similarity.shape[0], num_classes)
        vote.scatter_add_(1, labels, weights)
        votes.append(vote)
    return torch.cat(votes, dim=0)


def accuracy_from_scores(scores, targets):
    """Top-1 and Top-5 accuracy from class scores. Top-5 uses every class when there are fewer than five."""
    targets = targets.long()
    top1 = int((scores.argmax(dim=1) == targets).sum())
    k = min(5, scores.shape[1])
    shortlist = scores.topk(k, dim=1).indices
    top5 = int((shortlist == targets.unsqueeze(1)).any(dim=1).sum())
    total = targets.numel()
    return {
        "top1": top1 / total,
        "top5": top5 / total,
        "predictions": scores.argmax(dim=1),
    }


def _unshuffled_loader(datamodule, dataset):
    return DataLoader(
        dataset,
        batch_size=datamodule.batch_size,
        num_workers=datamodule.num_workers,
        shuffle=False,
    )


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def embed_loader(module, loader, device):
    """Clean representations. The encoder is in eval mode and batches stay small."""
    module = module.to(device)
    module.eval()
    features = []
    labels = []
    for images, batch_labels in loader:
        features.append(module.encode(images.to(device)).cpu())
        labels.append(batch_labels.cpu())
    return torch.cat(features), torch.cat(labels)


def _results_path(name, official_test=False):
    """Validation stays in results/. Official test files go in results/official_test/."""
    directory = Path(getattr(config, "RESULTS_DIR", "results"))
    if official_test:
        directory = directory / "official_test"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def _encoder_source():
    source = getattr(config, "PRETRAINED_ENCODER", None) or config.ENCODER_PATH
    if not Path(source).is_file():
        raise FileNotFoundError(f"No encoder at {source}. Train that encoder before evaluating it.")
    return source


def _load_encoder_module():
    """The saved convolutional encoder. The projector is not in this file."""
    encoder = build_encoder(config.LATENT_DIM)
    state = torch.load(_encoder_source(), map_location="cpu", weights_only=True)
    encoder.load_state_dict(state)

    class _Encoder(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.encoder = backbone

        def encode(self, images):
            return self.encoder(images)

    return _Encoder(encoder)


def run_knn(label_fraction, split, chunk=256):
    """k-NN of clean embeddings. The bank is the labeled training subset."""
    if getattr(config, "PROXY_PER_CLASS", None):
        config.LABEL_FRACTION = 1.0
    else:
        config.LABEL_FRACTION = label_fraction / 100
    datamodule = build_datamodule()
    datamodule.prepare_data()
    datamodule.setup()
    module = _load_encoder_module()
    device = pick_device()
    bank, bank_labels = embed_loader(module, _unshuffled_loader(datamodule, datamodule.train_ds), device)
    query_set = datamodule.val_ds if split == "val" else datamodule.test_ds
    query, query_labels = embed_loader(module, _unshuffled_loader(datamodule, query_set), device)
    scores = weighted_knn(
        query,
        bank,
        bank_labels,
        k=getattr(config, "KNN_K", 20),
        num_classes=config.NUM_CLASSES,
        chunk=chunk,
    )
    measured = accuracy_from_scores(scores, query_labels)
    payload = {
        "experiment": config.EXPERIMENT_NAME,
        "protocol": "knn",
        "dataset": getattr(config, "DATASET", "tinyimagenet"),
        "split": split,
        "label_fraction": label_fraction,
        "top1": measured["top1"],
        "top5": measured["top5"],
    }
    suffix = "knn_val" if getattr(config, "PROXY_PER_CLASS", None) else f"knn_{split}_f{label_fraction}"
    path = _results_path(f"{config.EXPERIMENT_NAME}_{suffix}.json", official_test=(split == "test"))
    path.write_text(json.dumps(payload, indent=2))
    print(f"k-NN {split} top-1 {measured['top1']:.4f}, top-5 {measured['top5']:.4f}")
    print(f"Saved {path}")
    return payload


def _load_simclr():
    """Full SimCLR checkpoint. z-hat needs the projector, which encoder.pt omits."""
    checkpoint = Path(config.CHECKPOINT_DIR) / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No SimCLR checkpoint at {checkpoint}. Geometry on z requires the projector."
        )
    return SimCLR.load_from_checkpoint(checkpoint, map_location="cpu")


def _std_summary(embeddings):
    """Per-coordinate population std, plus the mean and minimum of that vector."""
    std = collapse_std_per_dim(embeddings)
    values = [float(item) for item in std.detach().cpu()]
    mean_std = float(std.mean())
    min_std = float(std.min())
    if not values:
        raise ValueError("per-dimension standard deviation is empty")
    if any(not math.isfinite(item) or item < 0.0 for item in values):
        raise ValueError("per-dimension standard deviation must be finite and nonnegative")
    if not math.isclose(sum(values) / len(values), mean_std, rel_tol=0, abs_tol=1e-5):
        raise ValueError("mean of the per-dimension std does not match the summary")
    if not math.isclose(min(values), min_std, rel_tol=0, abs_tol=1e-5):
        raise ValueError("minimum of the per-dimension std does not match the summary")
    return values, mean_std, min_std


def _dataset_geometry(first, second, max_points):
    """Alignment of the pairs, then uniformity and std on both views together."""
    both = torch.cat([first, second], dim=0)
    per_dim, mean_std, min_std = _std_summary(both)
    used = min(both.shape[0], max_points) if max_points is not None else both.shape[0]
    return {
        "alignment": float(alignment(first, second)),
        "uniformity": float(uniformity(both, max_points=max_points, seed=config.SEED)),
        "collapse_std_mean": mean_std,
        "collapse_std_min": min_std,
        "collapse_std_per_dim": per_dim,
        "points": int(both.shape[0]),
        "uniformity_points": int(used),
    }


def geometry_output_path(split, destination=None):
    """Historical geometry stays in results/. New evidence has its own directory."""
    name = f"{config.EXPERIMENT_NAME}_geometry_{split}.json"
    if destination is None:
        return _results_path(name, official_test=(split == "test"))
    if split != "val":
        raise PermissionError(
            "Geometry evidence written outside the historical results files is validation-only. "
            "It cannot read the official test split."
        )
    directory = Path(destination)
    if directory.name != "geometry_complete":
        raise ValueError("New geometry evidence must be written to a geometry_complete directory.")
    path = directory / f"{config.EXPERIMENT_NAME}_geometry_val.json"
    historical = Path(getattr(config, "RESULTS_DIR", "results")) / f"{config.EXPERIMENT_NAME}_geometry_val.json"
    if path.resolve() == historical.resolve():
        raise ValueError(f"Refusing to overwrite {historical}")
    directory.mkdir(parents=True, exist_ok=True)
    return path


def run_geometry(split, max_points=2048, destination=None, datamodule=None, model=None, extra=None):
    """Dataset-level geometry on z-hat, plus the same numbers on h.

    Alignment uses the two augmented views of each image. Uniformity and the
    per-dimension standard deviation use both of those views, L2-normalized.
    Uniformity is one log-mean-exp. If there are more than max_points vectors,
    one seeded subset of that size is drawn first. The standard deviation uses
    every vector, not that subset. The h block is a diagnostic and is not the
    assignment metric. destination writes a new file and does not replace the
    historical geometry JSON. A supplied datamodule is only for a synthetic check.
    """
    if destination is not None and split != "val":
        raise PermissionError(
            "Geometry evidence written outside the historical results files is validation-only. "
            "It cannot read the official test split."
        )
    if datamodule is None:
        datamodule = build_datamodule()
        datamodule.prepare_data()
        datamodule.setup()
    elif split != "val":
        raise PermissionError("A synthetic geometry run cannot open the official test split.")
    if model is None:
        model = _load_simclr()
    model = model.to(pick_device())
    model.eval()
    clean = datamodule.val_ds if split == "val" else datamodule.test_ds
    transform = ContrastiveTransformations(build_view_transform(getattr(config, "AUGMENTATIONS", "full")))
    views = DataLoader(
        TwoViewDataset(clean, transform),
        batch_size=datamodule.batch_size,
        num_workers=0,
        shuffle=False,
    )
    torch.manual_seed(config.SEED)
    z1_parts, z2_parts, h1_parts, h2_parts = [], [], [], []
    with torch.no_grad():
        for (view_i, view_j), _ in views:
            h1 = model.encode(view_i.to(model.device))
            h2 = model.encode(view_j.to(model.device))
            z1_parts.append(model.projector(h1).float().cpu())
            z2_parts.append(model.projector(h2).float().cpu())
            h1_parts.append(h1.float().cpu())
            h2_parts.append(h2.float().cpu())
    z_metrics = _dataset_geometry(torch.cat(z1_parts), torch.cat(z2_parts), max_points)
    h_metrics = _dataset_geometry(torch.cat(h1_parts), torch.cat(h2_parts), max_points)
    if z_metrics["points"] != h_metrics["points"]:
        raise RuntimeError("z and h geometry were computed on different numbers of embeddings")
    payload = {
        "experiment": config.EXPERIMENT_NAME,
        "protocol": "geometry",
        "dataset": getattr(config, "DATASET", "tinyimagenet"),
        "split": split,
        "alignment_z": z_metrics["alignment"],
        "uniformity_z": z_metrics["uniformity"],
        "collapse_std_z_mean": z_metrics["collapse_std_mean"],
        "collapse_std_z_min": z_metrics["collapse_std_min"],
        "collapse_std_z_per_dim": z_metrics["collapse_std_per_dim"],
        "alignment_h": h_metrics["alignment"],
        "uniformity_h": h_metrics["uniformity"],
        "collapse_std_h_mean": h_metrics["collapse_std_mean"],
        "collapse_std_h_min": h_metrics["collapse_std_min"],
        "collapse_std_h_per_dim": h_metrics["collapse_std_per_dim"],
        "projection_dim": len(z_metrics["collapse_std_per_dim"]),
        "latent_dim": len(h_metrics["collapse_std_per_dim"]),
        "num_embeddings": z_metrics["points"],
        "uniformity_max_points": max_points,
        "uniformity_seed": config.SEED,
        "uniformity_points_z": z_metrics["uniformity_points"],
        "uniformity_note": (
            "Uniformity is a single log-mean-exp on L2-normalized vectors from both "
            "augmented views. When the set is larger than uniformity_max_points, one "
            "seeded subset is used. Batch averages are not combined. "
            "The per-dimension standard deviation uses every embedding."
        ),
    }
    if extra:
        payload.update(extra)
    path = geometry_output_path(split, destination)
    path.write_text(json.dumps(payload, indent=2))
    print(
        f"Geometry {split}: alignment_z {payload['alignment_z']:.4f}, "
        f"uniformity_z {payload['uniformity_z']:.4f}, "
        f"std_z mean {payload['collapse_std_z_mean']:.4f}"
    )
    print(f"Saved {path}")
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a saved encoder. This does not train.")
    parser.add_argument("--config", default="b1_ntxent_t0p07")
    parser.add_argument("--protocol", choices=("knn", "geometry"), required=True)
    parser.add_argument("--label-fraction", type=int, default=100)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    return parser.parse_args()


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="b1_ntxent_t0p07")
    known, _ = pre.parse_known_args()
    config.load(known.config)
    args = parse_args()
    if args.split == "test":
        config.require_official_test()
    if args.protocol == "knn":
        run_knn(args.label_fraction, args.split)
    else:
        run_geometry(args.split)


if __name__ == "__main__":
    main()
