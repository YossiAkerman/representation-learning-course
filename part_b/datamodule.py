"""Tiny-ImageNet and CIFAR-100 splits, plus an optional two-view loader.

The index split is the Part A split: seed 42 holds out 50 images per class,
and the official test split is never part of that holdout. SimCLR wraps the
training and validation images in two augmented views. k-NN reads the clean
datasets on this module, not those loaders.
"""

import torch
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from torchvision.transforms import functional as TF
from datasets import load_dataset

import config
from splits import load_or_create_subset


class TinyImageNetSubset(Dataset):
    """Images from one Hugging Face split, restricted to a list of row indices.

    Each image is converted to RGB and then to a float tensor in [0, 1].
    The label is returned so a later probe can reuse this loader. SimCLR
    does not train on it.
    """

    def __init__(self, hf_split, indices):
        self.hf_split = hf_split
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        # Index the row first. Reading the image column as a whole decodes every file.
        row = self.hf_split[int(self.indices[i])]
        image = row["image"].convert("RGB")
        x = TF.to_tensor(image)  # [3, H, W], values in [0, 1]
        y = int(row["label"])
        return x, y


class TwoViewDataset(Dataset):
    """Two independent draws of one view transform, plus the original label."""

    def __init__(self, base, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        return self.transform(image), label


def balanced_train_val_split(labels, val_per_class, num_classes, seed):
    """Hold out exactly val_per_class indices from each class.

    One generator walks the classes in order, so the same seed always
    yields the same sets. The two sets partition the original training
    indices: nothing is shared, and nothing is dropped.
    """
    labels = torch.as_tensor(labels, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    train_parts = []
    val_parts = []
    for class_id in range(num_classes):
        class_indices = torch.where(labels == class_id)[0]
        if class_indices.numel() < val_per_class:
            raise ValueError(
                f"Class {class_id} has {class_indices.numel()} images, "
                f"which is fewer than the {val_per_class} required for validation."
            )
        perm = torch.randperm(class_indices.numel(), generator=generator)
        shuffled = class_indices[perm]
        val_parts.append(shuffled[:val_per_class])
        train_parts.append(shuffled[val_per_class:])

    # Sorted indices keep the validation order fixed across runs. The training
    # loader still shuffles each epoch.
    train_indices = torch.cat(train_parts).sort().values.tolist()
    val_indices = torch.cat(val_parts).sort().values.tolist()
    return train_indices, val_indices


def class_counts(labels, num_classes):
    """Per-class counts, or None when a split has no class labels."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    if labels.numel() == 0 or int(labels.min()) < 0:
        return None
    return torch.bincount(labels, minlength=num_classes)


class TinyImageNetDataModule(pl.LightningDataModule):
    """Tiny-ImageNet from Hugging Face, with a balanced validation holdout.

    The original training split has 100,000 images. 50 images per class are
    held out for validation (10,000). The remaining 90,000 are the training
    set. The dataset's valid split (10,000) is the official test set and is
    not used to build the other two.
    """

    def __init__(
        self,
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED,
        val_per_class=config.VAL_PER_CLASS,
        num_classes=config.NUM_CLASSES,
        dataset_name=config.DATASET_NAME,
        label_fraction=1.0,
        proxy_per_class=None,
        splits_dir="splits",
        two_views=False,
        view_transform=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.val_per_class = val_per_class
        self.num_classes = num_classes
        self.dataset_name = dataset_name
        self.label_fraction = label_fraction
        self.proxy_per_class = proxy_per_class
        self.splits_dir = splits_dir
        self.split_name = "tinyimagenet"
        self.two_views = two_views
        self.view_transform = view_transform

    def prepare_data(self):
        # Download once. setup() reads the cached copy.
        load_dataset(self.dataset_name, cache_dir=self.data_dir)

    def setup(self, stage=None):
        ds = load_dataset(self.dataset_name, cache_dir=self.data_dir)
        train_labels = ds["train"]["label"]
        self.train_indices, self.val_indices = balanced_train_val_split(
            train_labels,
            val_per_class=self.val_per_class,
            num_classes=self.num_classes,
            seed=self.seed,
        )
        self.test_indices = list(range(len(ds["valid"])))

        label_tensor = torch.as_tensor(train_labels, dtype=torch.long)
        self.train_labels = label_tensor[self.train_indices]
        self.val_labels = label_tensor[self.val_indices]
        self.test_labels = torch.as_tensor(ds["valid"]["label"], dtype=torch.long)
        self.train_source = ds["train"]
        self.test_source = ds["valid"]
        self._apply_train_subset()

        self.train_ds = TinyImageNetSubset(ds["train"], self.train_indices)
        self.val_ds = TinyImageNetSubset(ds["train"], self.val_indices)
        self.test_ds = TinyImageNetSubset(ds["valid"], self.test_indices)

    def _apply_train_subset(self):
        """Restrict training images to a saved proxy subset or label fraction.

        Validation and the official test split are left unchanged.
        """
        if self.proxy_per_class:
            total = int(self.proxy_per_class) * self.num_classes
            kind = f"proxy_{self.proxy_per_class}"
        elif self.label_fraction < 1 - 1e-9:
            total = int(round(len(self.train_indices) * self.label_fraction))
            kind = f"fraction_{int(round(self.label_fraction * 100))}"
        else:
            return

        path = Path(self.splits_dir) / f"{self.split_name}_{kind}.json"
        pool_indices = list(self.train_indices)
        pool_labels = self.train_labels
        chosen = load_or_create_subset(
            path,
            pool_indices,
            pool_labels,
            total,
            self.num_classes,
            self.seed,
            kind,
        )
        position = {int(index): row for row, index in enumerate(pool_indices)}
        self.train_indices = chosen
        self.train_labels = pool_labels[[position[int(index)] for index in chosen]]

    def _loader(self, dataset, shuffle, drop_last=False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            drop_last=drop_last,
        )

    def train_dataloader(self):
        # drop_last keeps every contrastive step at the configured batch size.
        # The other rows of the batch are the negatives.
        dataset = self.train_ds
        drop_last = False
        if self.two_views:
            dataset = TwoViewDataset(self.train_ds, self._require_transform())
            drop_last = True
        return self._loader(dataset, shuffle=True, drop_last=drop_last)

    def val_dataloader(self):
        dataset = self.val_ds
        if self.two_views:
            dataset = TwoViewDataset(self.val_ds, self._require_transform())
        return self._loader(dataset, shuffle=False)

    def test_dataloader(self):
        # Official test images stay clean. Downstream --test uses this loader
        # for a linear probe. Contrastive test loss is not computed here.
        return self._loader(self.test_ds, shuffle=False)

    def _require_transform(self):
        if self.view_transform is None:
            raise RuntimeError("two_views=True requires a view transform.")
        return self.view_transform


def _batch_stats(loader):
    images, _ = next(iter(loader))
    return {
        "shape": tuple(images.shape),
        "min": float(images.min()),
        "max": float(images.max()),
    }


def verify_dataset(dm):
    """Load the splits and print sizes, class balance, shape, and pixel range.

    Pixel range is measured on one batch from each split. ToTensor maps an
    8-bit image onto [0, 1], so this checks that conversion rather than
    scanning every file.
    """
    dm.prepare_data()
    dm.setup()

    overlap = len(set(dm.train_indices) & set(dm.val_indices))
    train_counts = class_counts(dm.train_labels, dm.num_classes)
    val_counts = class_counts(dm.val_labels, dm.num_classes)
    test_counts = class_counts(dm.test_labels, dm.num_classes)
    train_batch = _batch_stats(dm.train_dataloader())
    val_batch = _batch_stats(dm.val_dataloader())
    test_batch = _batch_stats(dm.test_dataloader())
    pixel_min = min(train_batch["min"], val_batch["min"], test_batch["min"])
    pixel_max = max(train_batch["max"], val_batch["max"], test_batch["max"])

    report = {
        "train_size": len(dm.train_ds),
        "val_size": len(dm.val_ds),
        "test_size": len(dm.test_ds),
        "overlap": overlap,
        "train_count_min": None if train_counts is None else int(train_counts.min()),
        "train_count_max": None if train_counts is None else int(train_counts.max()),
        "val_count_min": None if val_counts is None else int(val_counts.min()),
        "val_count_max": None if val_counts is None else int(val_counts.max()),
        "test_count_min": None if test_counts is None else int(test_counts.min()),
        "test_count_max": None if test_counts is None else int(test_counts.max()),
        "sample_shape": train_batch["shape"],
        "val_shape": val_batch["shape"],
        "test_shape": test_batch["shape"],
        "pixel_min": pixel_min,
        "pixel_max": pixel_max,
    }

    print("Tiny-ImageNet split check")
    print(f"  train: {report['train_size']} (per class {report['train_count_min']}..{report['train_count_max']})")
    print(f"  val:   {report['val_size']} (per class {report['val_count_min']}..{report['val_count_max']})")
    test_balance = (
        "labels unavailable"
        if report["test_count_min"] is None
        else f"per class {report['test_count_min']}..{report['test_count_max']}"
    )
    print(f"  test:  {report['test_size']} ({test_balance})")
    print(f"  train/val index overlap: {report['overlap']}")
    print(f"  batch shape: {report['sample_shape']}")
    print(f"  pixel range over one batch per split: [{report['pixel_min']:.4f}, {report['pixel_max']:.4f}]")
    return report


class CIFAR100Images(Dataset):
    """CIFAR-100 images resized to 64x64 RGB tensors in [0, 1]."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, label = self.base[int(self.indices[i])]
        image = TF.resize(image.convert("RGB"), [64, 64], interpolation=TF.InterpolationMode.BILINEAR)
        return TF.to_tensor(image), int(label)


class CIFAR100DataModule(pl.LightningDataModule):
    """CIFAR-100 resized to the Tiny-ImageNet input size.

    Fifty images per class are held out of the official training split
    (45,000 train, 5,000 validation). The official test split (10,000)
    stays separate and is not used to build the holdout. No encoder is
    pretrained on this dataset. Probes load a Tiny-ImageNet encoder.
    """

    def __init__(
        self,
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        seed=config.SEED,
        val_per_class=50,
        num_classes=100,
        label_fraction=1.0,
        proxy_per_class=None,
        splits_dir="splits",
        two_views=False,
        view_transform=None,
    ):
        super().__init__()
        self.data_dir = str(Path(data_dir) / "cifar100")
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.val_per_class = val_per_class
        self.num_classes = num_classes
        self.label_fraction = label_fraction
        self.proxy_per_class = proxy_per_class
        self.splits_dir = splits_dir
        self.split_name = "cifar100"
        self.two_views = two_views
        self.view_transform = view_transform

    def prepare_data(self):
        from torchvision.datasets import CIFAR100

        CIFAR100(self.data_dir, train=True, download=True)
        CIFAR100(self.data_dir, train=False, download=True)

    def setup(self, stage=None):
        from torchvision.datasets import CIFAR100

        train_source = CIFAR100(self.data_dir, train=True, download=False)
        test_source = CIFAR100(self.data_dir, train=False, download=False)
        self.train_source = train_source
        self.test_source = test_source
        self.train_indices, self.val_indices = balanced_train_val_split(
            train_source.targets,
            val_per_class=self.val_per_class,
            num_classes=self.num_classes,
            seed=self.seed,
        )
        self.test_indices = list(range(len(test_source)))
        source_labels = torch.as_tensor(train_source.targets, dtype=torch.long)
        self.train_labels = source_labels[self.train_indices]
        self.val_labels = source_labels[self.val_indices]
        self.test_labels = torch.as_tensor(test_source.targets, dtype=torch.long)
        self._apply_train_subset()

        self.train_ds = CIFAR100Images(train_source, self.train_indices)
        self.val_ds = CIFAR100Images(train_source, self.val_indices)
        self.test_ds = CIFAR100Images(test_source, self.test_indices)

    _apply_train_subset = TinyImageNetDataModule._apply_train_subset
    _loader = TinyImageNetDataModule._loader
    train_dataloader = TinyImageNetDataModule.train_dataloader
    val_dataloader = TinyImageNetDataModule.val_dataloader
    test_dataloader = TinyImageNetDataModule.test_dataloader
    _require_transform = TinyImageNetDataModule._require_transform
