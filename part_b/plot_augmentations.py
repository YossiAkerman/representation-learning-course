"""Draw the training augmentations on one Tiny-ImageNet training image.

The official test split is not read. Each panel calls the same transform
used in training. Seed 42 makes the figure reproducible.

    python plot_augmentations.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset

from augmentations import FULL_RECIPE, ContrastiveTransformations, build_view_transform
from datamodule import TinyImageNetSubset, balanced_train_val_split

SEED = 42
VAL_PER_CLASS = 50
NUM_CLASSES = 200
DATASET_NAME = "zh-plus/tiny-imagenet"
DATA_DIR = "dataset/"

SINGLES = (
    ("Crop", ("crop",)),
    ("Flip", ("flip",)),
    ("Color jitter", ("jitter",)),
    ("Gaussian blur", ("blur",)),
)
PAIRS = (
    ("Crop + flip", ("crop", "flip")),
    ("Crop + jitter", ("crop", "jitter")),
    ("Crop + blur", ("crop", "blur")),
    ("Flip + jitter", ("flip", "jitter")),
    ("Flip + blur", ("flip", "blur")),
    ("Jitter + blur", ("jitter", "blur")),
)


def training_image():
    """First class-0 image in the seeded training split. The test split is not opened."""
    dataset = load_dataset(DATASET_NAME, cache_dir=DATA_DIR)
    train_labels = dataset["train"]["label"]
    train_indices, _ = balanced_train_val_split(train_labels, VAL_PER_CLASS, NUM_CLASSES, SEED)
    labels = torch.as_tensor(train_labels, dtype=torch.long)[train_indices]
    position = int(torch.where(labels == 0)[0][0])
    image, label = TinyImageNetSubset(dataset["train"], train_indices)[position]
    return image, int(label), int(train_indices[position])


def _changed(image, transformed):
    return not torch.allclose(image, transformed)


def apply_once(image, names, seed):
    """One draw of the training transform. The seed is advanced until the image changes.

    Flip and blur are applied with probability below one, so the first draw can
    be a no-op. The search starts at `seed` and is deterministic.
    """
    for offset in range(64):
        torch.manual_seed(seed + offset)
        transformed = build_view_transform(names)(image)
        if _changed(image, transformed):
            return transformed
    torch.manual_seed(seed)
    return build_view_transform(names)(image)


def full_recipe_views(image):
    torch.manual_seed(SEED)
    return ContrastiveTransformations(build_view_transform(FULL_RECIPE))(image)


def _show(axis, image, title):
    axis.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
    axis.set_title(title, fontsize=9)
    axis.set_axis_off()


def main():
    image, label, row = training_image()
    panels = [("Original", image)]
    panels.extend((title, apply_once(image, names, SEED)) for title, names in SINGLES)
    panels.extend((title, apply_once(image, names, SEED)) for title, names in PAIRS)
    view_i, view_j = full_recipe_views(image)
    panels.append(("Full recipe, view 1", view_i))
    panels.append(("Full recipe, view 2", view_j))

    figure = plt.figure(figsize=(12.5, 7.2), dpi=140)
    outer = figure.add_gridspec(3, 1, hspace=0.32)
    placements = (
        (outer[0].subgridspec(1, 5, wspace=0.08), range(5)),
        (outer[1].subgridspec(1, 6, wspace=0.08), range(6)),
        (outer[2].subgridspec(1, 6, wspace=0.08), (2, 3)),
    )
    cursor = 0
    for spec, columns in placements:
        for column in columns:
            _show(figure.add_subplot(spec[0, column]), panels[cursor][1], panels[cursor][0])
            cursor += 1
    figure.suptitle(
        f"Tiny-ImageNet training row {row}, class {label}. Seed {SEED}. "
        "Each panel uses the training augmentation.",
        fontsize=11,
    )
    destination = Path("figures") / "b2_augmentation_examples.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
