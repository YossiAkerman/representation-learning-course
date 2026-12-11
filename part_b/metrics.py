"""Alignment, uniformity, and per-dimension standard deviation.

The assignment reports these on L2-normalized projection vectors z-hat.
The same functions also run on the encoder vectors h. Those h numbers are
diagnostics and are stored under separate names.

Uniformity is one log-mean-exp over the whole set of vectors. An average of
per-batch uniformity values is a different number and is not used.

When the set is larger than max_points, a single seeded subset is drawn first.
The pairwise sum is then exact on that subset. The seed and the cap are
written next to the metric.
"""

import torch
import torch.nn.functional as F


def alignment(z1, z2):
    """Mean squared distance between the two views of one image.

    Both arguments are L2-normalized. Zero means the two views land on the same point.
    """
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    return (z1 - z2).pow(2).sum(dim=-1).mean()


def uniformity(embeddings, t=2.0, max_points=None, seed=42):
    """Dataset-level log of the average pairwise Gaussian potential.

    Lower means the points are more spread on the sphere. Self-pairs are
    excluded. max_points draws one seeded subset before the pairwise sum.
    Do not average this value across batches and call the result uniformity.
    """
    z = F.normalize(embeddings.float(), dim=-1)
    if max_points is not None and z.shape[0] > max_points:
        generator = torch.Generator().manual_seed(seed)
        index = torch.randperm(z.shape[0], generator=generator)[:max_points]
        z = z[index.to(z.device)]
    if z.shape[0] < 2:
        raise ValueError("uniformity needs at least two embeddings")
    similarity = torch.mm(z, z.t())
    distance = (2 - 2 * similarity).clamp(min=0)
    eye = torch.eye(distance.shape[0], device=distance.device, dtype=torch.bool)
    values = torch.exp(-float(t) * distance.masked_select(~eye))
    return torch.log(values.mean())


def collapse_std_per_dim(embeddings):
    """Population standard deviation of each coordinate after L2 normalization.

    The result has one value per embedding dimension: 128 for a projection z,
    or 256 for an encoder representation h. Population std (not the sample
    std) is used, so a constant set of any size stays at 0 instead of NaN.
    """
    z = F.normalize(embeddings.float(), dim=-1)
    return z.std(dim=0, unbiased=False)


def collapse_std(embeddings):
    """Mean and minimum per-dimension std of L2-normalized embeddings.

    A collapsed encoder maps every image to one point, so both numbers are 0.
    Population std is used so a constant batch of any size stays defined.
    """
    std = collapse_std_per_dim(embeddings)
    return std.mean(), std.min()
