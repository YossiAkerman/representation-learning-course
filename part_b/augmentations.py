"""SimCLR views for a 64x64 RGB image already scaled to [0, 1].

The encoder was built for that range in Part A. These transforms stay inside
it. Evaluation k-NN does not use this module; it embeds the clean image.
"""

import torch
from torchvision.transforms import v2


# Crop, then flip, then color, then grayscale, then blur. A subset keeps this order
# so a pair is not a different recipe from the same two ops listed backwards.
ORDER = ("crop", "flip", "jitter", "grayscale", "blur")
FULL_RECIPE = ORDER
CANDIDATES = ("crop", "flip", "jitter", "blur")


def resolve_augmentations(value):
    """Return augmentation names in recipe order.

    "full" is the SimCLR reference: the four ablation candidates plus grayscale.
    """
    if value is None or value == "full":
        return FULL_RECIPE
    if isinstance(value, str):
        names = tuple(part.strip() for part in value.replace(",", "+").split("+") if part.strip())
    else:
        names = tuple(value)
    unknown = set(names) - set(ORDER)
    if unknown:
        raise ValueError(f"Unknown augmentations {sorted(unknown)}. Known ops: {ORDER}.")
    return tuple(name for name in ORDER if name in set(names))


def build_view_transform(names):
    """One stochastic view. The output is clamped back to [0, 1]."""
    chosen = resolve_augmentations(names)
    color_jitter = v2.ColorJitter(0.8, 0.8, 0.8, 0.2)
    ops = {
        "crop": v2.RandomResizedCrop(size=64, scale=(0.2, 1.0)),
        "flip": v2.RandomHorizontalFlip(p=0.5),
        "jitter": v2.RandomApply([color_jitter], p=0.8),
        "grayscale": v2.RandomGrayscale(p=0.2),
        "blur": v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
    }
    steps = [ops[name] for name in chosen]
    steps.append(_clamp)
    return v2.Compose(steps)


def _clamp(image):
    return image.clamp(0, 1)


class ContrastiveTransformations:
    """Apply one transform twice and return the two views.

    Each call samples new random parameters, so the two views differ.
    """

    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, image):
        return self.base_transforms(image), self.base_transforms(image)
