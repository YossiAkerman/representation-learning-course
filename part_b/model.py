"""Encoder, linear probe, and SimCLR.

The encoder is the same 64x64 stack as Part A. SimCLR trains it with a
projection head and then discards the head. The saved file is the encoder only,
so k-NN and the linear probe can load it.
"""

import torch
from torch import nn, optim
import pytorch_lightning as pl
import torch.nn.functional as F
import torchmetrics

from losses import nt_logistic_loss, nt_xent_loss, triplet_loss
from metrics import alignment, collapse_std, uniformity


def build_encoder(latent_dim):
    """Lecture-4 convolutional encoder for a 64x64 RGB image.

    Two stride-2 convolutions halve the map twice (64 -> 32 -> 16). A linear
    layer then compresses 64*16*16 numbers into h. Every Part B run uses this
    stack, so encoder files stay interchangeable.
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
        nn.ReLU(),
        nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
        nn.Linear(64 * 16 * 16, latent_dim),  # [B, 16384] -> [B, latent_dim]
    )


def _accuracy_metrics(num_classes):
    """Separate train, validation, and test meters so their state does not mix."""
    metrics = {}
    for stage in ("train", "val", "test"):
        metrics[f"{stage}_top1"] = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        metrics[f"{stage}_top5"] = torchmetrics.Accuracy(
            task="multiclass", num_classes=num_classes, top_k=5
        )
    return metrics


def _classification_step(module, batch, stage):
    x, y = batch
    logits = module(x)
    loss = module.loss_fn(logits, y)
    top1 = getattr(module, f"{stage}_top1")(logits, y)
    top5 = getattr(module, f"{stage}_top5")(logits, y)
    module.log(f"{stage}_loss", loss, on_step=(stage == "train"), on_epoch=True, prog_bar=True)
    module.log(f"{stage}_accuracy", top1, on_step=(stage == "train"), on_epoch=True, prog_bar=True)
    module.log(f"{stage}_top5", top5, on_step=False, on_epoch=True, prog_bar=True)
    return loss


class EncoderClassifier(pl.LightningModule):
    """Pretrained encoder plus a new linear head.

    freeze_encoder=True trains only the head. The encoder file is the
    representation being evaluated. This module does not load a projector.
    """

    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path, freeze_encoder):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.freeze_encoder = freeze_encoder

        self.encoder = build_encoder(latent_dim)
        state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(state_dict)
        self.head = nn.Linear(latent_dim, num_classes)

        if self.freeze_encoder:
            self.encoder.eval()
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

        self.loss_fn = nn.CrossEntropyLoss()
        for name, metric in _accuracy_metrics(num_classes).items():
            setattr(self, name, metric)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, x):
        """Frozen representation h. x is [B, 3, 64, 64]."""
        return self.encoder(x)

    def forward(self, x):
        return self.head(self.encode(x))

    def training_step(self, batch, batch_idx):
        return _classification_step(self, batch, "train")

    def validation_step(self, batch, batch_idx):
        return _classification_step(self, batch, "val")

    def test_step(self, batch, batch_idx):
        return _classification_step(self, batch, "test")

    def configure_optimizers(self):
        parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return optim.Adam(parameters, lr=self.lr)


class SimCLR(pl.LightningModule):
    """Contrastive pretraining on two views of each image.

    The encoder is build_encoder, so the file written by train.py loads in
    EncoderClassifier. Each view is encoded to h and projected to z. The loss
    is computed on z. The projector is not part of the saved representation.
    """

    def __init__(self, learning_rate, latent_dim, projector_dim, temperature, margin, loss_name):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.temperature = temperature
        self.margin = margin
        self.loss_name = loss_name

        self.encoder = build_encoder(latent_dim)
        # g(h): Linear -> ReLU -> Linear. The hidden layer is four times the output width.
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )
        self._reset_geometry_batches()

    def _reset_geometry_batches(self):
        self._geo_z1 = []
        self._geo_z2 = []
        self._geo_h1 = []
        self._geo_h2 = []

    def on_validation_epoch_start(self):
        self._reset_geometry_batches()

    def encode(self, x):
        """Representation h, before the projector."""
        return self.encoder(x)

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        # This is the contrastive loss on augmented views. Model selection uses
        # validation k-NN on clean images, not this number.
        return self._common_step(batch, "val")

    def _common_step(self, batch, mode):
        (view_i, view_j), _ = batch  # two augmented views, each [B, 3, 64, 64]

        h1 = self.encoder(view_i)  # [B, latent_dim]
        h2 = self.encoder(view_j)
        z1 = self.projector(h1)  # [B, projector_dim]
        z2 = self.projector(h2)
        loss = self._loss(z1, z2)

        self.log(f"{mode}_loss", loss, on_step=(mode == "train"), on_epoch=True, prog_bar=True)
        stats = self._pair_stats(z1, z2)
        self.log_dict(
            {f"{mode}_{name}": value for name, value in stats.items()},
            on_step=(mode == "train"),
            on_epoch=True,
        )
        if mode == "val":
            # Kept until the epoch ends so uniformity is one dataset log-mean-exp.
            self._geo_z1.append(z1.detach().float().cpu())
            self._geo_z2.append(z2.detach().float().cpu())
            self._geo_h1.append(h1.detach().float().cpu())
            self._geo_h2.append(h2.detach().float().cpu())
        return loss

    def on_validation_epoch_end(self):
        if not self._geo_z1:
            return
        z1 = torch.cat(self._geo_z1)
        z2 = torch.cat(self._geo_z2)
        h1 = torch.cat(self._geo_h1)
        h2 = torch.cat(self._geo_h2)
        self._log_dataset_geometry(z1, z2, "z")
        self._log_dataset_geometry(h1, h2, "h")
        self._reset_geometry_batches()

    def _log_dataset_geometry(self, first, second, space):
        """One alignment, one uniformity, and one std on the full validation pass.

        space is "z" for the projection or "h" for the encoder. The h names are
        diagnostics. Selection uses the z names.
        """
        both = torch.cat([first, second], dim=0)
        mean_std, min_std = collapse_std(both)
        values = {
            f"val_alignment_{space}": alignment(first, second),
            f"val_uniformity_{space}": uniformity(both, max_points=2048, seed=42),
            f"val_collapse_std_{space}_mean": mean_std,
            f"val_collapse_std_{space}_min": min_std,
        }
        self.log_dict(values, on_step=False, on_epoch=True)

    def _loss(self, z1, z2):
        if self.loss_name == "nt_xent":
            return nt_xent_loss(z1, z2, self.temperature)
        if self.loss_name == "nt_logistic":
            return nt_logistic_loss(z1, z2, self.temperature)
        if self.loss_name == "triplet":
            return triplet_loss(z1, z2, self.margin)
        raise ValueError(f"Unknown loss {self.loss_name!r}. Use 'nt_xent', 'nt_logistic', or 'triplet'.")

    def _pair_stats(self, z1, z2):
        """Cosine of the positive pair and of the other pairs. Not part of the loss."""
        z1 = F.normalize(z1.detach().float(), dim=-1)
        z2 = F.normalize(z2.detach().float(), dim=-1)
        pair = torch.mm(z1, z2.t())
        eye = torch.eye(pair.shape[0], dtype=torch.bool, device=pair.device)
        n_negatives = pair.shape[0] * (pair.shape[0] - 1)
        return {
            "pos_sim": pair.diag().mean(),
            "neg_sim": pair.masked_fill(eye, 0).sum() / n_negatives,
        }

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)
