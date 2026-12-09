"""Contrastive losses on two views of a batch.

Every loss L2-normalizes its inputs in float32. Mixed precision then cannot
overflow the exp(similarity / temperature) term.
"""

import torch
import torch.nn.functional as F


def _unit_pair(z1, z2):
    """L2-normalized views in float32. Cosine similarity is their dot product."""
    if z1.shape != z2.shape:
        raise ValueError(f"The two views must have the same shape, got {tuple(z1.shape)} and {tuple(z2.shape)}.")
    if z1.ndim != 2:
        raise ValueError(f"Expected views of shape [N, D], got {tuple(z1.shape)}.")
    if z1.shape[0] < 2:
        raise ValueError("A contrastive loss needs at least two images in the batch.")
    return F.normalize(z1.float(), dim=-1), F.normalize(z2.float(), dim=-1)


def positive_index(n_images, device=None):
    """Row of the other view of the same image in the stacked [z1; z2] matrix.

    Image i occupies row i and row i + N. Each of those rows is the other's positive.
    """
    if n_images < 2:
        raise ValueError("A contrastive loss needs at least two images in the batch.")
    index = torch.arange(2 * n_images, device=device)
    return (index + n_images) % (2 * n_images)


def negative_mask(n_images, device=None):
    """True at the 2N - 2 negatives of each anchor.

    The stacked batch has 2N views. Self-pairs and positive pairs are False.
    This is the assignment set N(i). The lecture triplet uses a smaller set:
    only the other rows of z2, and only z1 is the anchor.
    """
    two_n = 2 * n_images
    index = torch.arange(two_n, device=device)
    positive = positive_index(n_images, device=device)
    eye = torch.eye(two_n, device=device, dtype=torch.bool)
    positive_pair = torch.zeros(two_n, two_n, device=device, dtype=torch.bool)
    positive_pair[index, positive] = True
    return ~(eye | positive_pair)


def nt_xent_loss(z1, z2, temperature):
    """NT-Xent on one positive pair (z1[i], z2[i]) per image.

    Both views are stacked into one matrix. Each row is pulled toward its
    partner and pushed from every other row. Cross-entropy is the same
    objective as the lecture implementation: -log of the positive softmax
    entry, with the self-similarity removed.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z1, z2 = _unit_pair(z1, z2)
    out = torch.cat([z1, z2], dim=0)  # [2N, D]
    logits = torch.mm(out, out.t()) / temperature
    # The denominator is every other view, including the positive. Only the
    # self-similarity is removed. log_softmax stays finite when 1/temperature is large.
    logits = logits.masked_fill(torch.eye(out.shape[0], device=logits.device, dtype=torch.bool), float("-inf"))
    labels = positive_index(z1.shape[0], device=logits.device)
    return F.cross_entropy(logits, labels)


def nt_logistic_loss(z1, z2, temperature):
    """Assignment NT-Logistic. The positive term is not diluted by the negatives.

    Stack the L2-normalized views as [z1; z2]. s is cosine similarity and tau
    is the temperature. Anchor i has positive j, the other view of the same
    image. N(i) is the other 2N - 2 views. Self and the positive are excluded.

    The assignment objective for one anchor is

        L_i = -log sigmoid(s_ij / tau)
              - mean_{k in N(i)} log sigmoid(-s_ik / tau)

    The positive binary term is computed once. The negative terms are averaged
    first, and the two results are added with coefficient 1. The returned loss
    is the mean of L_i over anchors. Both terms use BCE-with-logits, which is
    the stable softplus form of those logs. There is no margin.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z1, z2 = _unit_pair(z1, z2)
    views = torch.cat([z1, z2], dim=0)  # [2N, D]
    logits = torch.mm(views, views.t()) / temperature
    n_images = z1.shape[0]
    index = torch.arange(views.shape[0], device=views.device)
    positive_logit = logits[index, positive_index(n_images, device=views.device)]
    positive_bce = F.binary_cross_entropy_with_logits(
        positive_logit, torch.ones_like(positive_logit), reduction="none"
    )
    negative_bce = F.binary_cross_entropy_with_logits(
        logits, torch.zeros_like(logits), reduction="none"
    )
    kept = negative_mask(n_images, device=views.device)
    negative_mean = negative_bce.masked_fill(~kept, 0).sum(dim=1) / kept.sum(dim=1)
    return (positive_bce + negative_mean).mean()


def triplet_loss(z1, z2, margin):
    """Margin triplet on cosine similarity, with the assignment set N(i).

    Stack the L2-normalized views as [z1; z2], 2N rows. Let s be their cosine
    similarity. Anchor i has positive j, the other view of the same image.
    N(i) is the other 2N - 2 views. Self and the positive are excluded.

    The assignment objective for one anchor is

        L_i = (1 / |N(i)|) * sum_{k in N(i)} max(0, s_ik - s_ij + m)

    The returned loss is the mean of L_i over anchors. Because every anchor
    has the same number of negatives, that is also the mean of the hinges.
    Squared Euclidean distance is not used. Temperature is not used.

    lec4/losses.py is a different loss. It anchors only z1, takes negatives
    only from the other rows of z2, and applies the hinge to squared Euclidean
    distance rather than to cosine similarity.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")
    z1, z2 = _unit_pair(z1, z2)
    views = torch.cat([z1, z2], dim=0)  # [2N, D]
    similarity = torch.mm(views, views.t())
    index = torch.arange(views.shape[0], device=views.device)
    positive = similarity[index, positive_index(z1.shape[0], device=views.device)]
    hinge = F.relu(similarity - positive.unsqueeze(1) + margin)
    kept = negative_mask(z1.shape[0], device=views.device)
    return hinge.masked_select(kept).mean()
