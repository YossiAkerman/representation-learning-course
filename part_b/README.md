# Part B: SimCLR losses and augmentation ablation

Contrastive pretraining on Tiny-ImageNet, then a linear probe and a CIFAR-100 transfer check. The encoder is the same 64×64 stack as Part A. `encoder.pt` stores that encoder only. `last.ckpt` stores the whole training module, including the projection head, so geometry on `z` has to load the checkpoint. Run every command from this directory.

```bash
pip install -r requirements.txt
python smoke_test.py
```

`dataset/` is the Hugging Face and CIFAR cache. It is gitignored. Seed 42 holds out 50 images per class. The official test split is not used to choose a hyperparameter.

## Shared training budget

Every comparable pretraining run uses latent size 256, a projection head of width 128 with a hidden layer of width 512, Adam at learning rate 0.001, and seed 42. Proxy runs last 2 epochs. Full runs and linear probes last 10 epochs. Probes use batch size 128 and a frozen encoder. k-NN is cosine similarity on clean `h`, with `k = 20`.

## B1. Contrastive losses

`python search.py --configs-only` writes the 12 proxy configs. `python search.py` trains them and writes `results/b1_trials.csv` plus the three 10-epoch configs. A finished proxy is skipped when its fit summary, `encoder.pt`, `results/<name>_knn_val.json`, and `results/<name>_geometry_val.json` all match that run. A partial run continues at the first missing stage. `results/<name>_knn_val_f100.json` is the full-run k-NN file and does not mark a proxy complete. The proxy search does not open the official test split.

The grid is NT-Xent and NT-Logistic at temperatures 0.07, 0.10, 0.20, and 0.50, and the margin triplet at margins 0.2, 0.5, 1.0, and 2.0. Batch size is 256. The view is the full SimCLR recipe. Each proxy config sets `PROXY_PER_CLASS = 20`: seed 42 keeps 20 training images from each of the 200 classes (4,000 images) and trains for two epochs. Validation stays the full 10,000-image holdout. The k-NN bank is that same 4,000-image subset. A full retrain sets `PROXY_PER_CLASS = None` and uses all 90,000 training images.

NT-Logistic uses cosine similarity s of L2-normalized projection vectors and temperature tau. For anchor i with positive j and negatives N(i),

L_i = -log sigmoid(s_ij / tau) - mean_{k in N(i)} log sigmoid(-s_ik / tau)

N(i) is the other 2N − 2 views. The positive term is computed once, the negative terms are averaged, and those two results are added with coefficient 1. The training loss is the mean of L_i. Averaging every pair together would give the positive term weight 1 / (2N − 1).

The margin triplet uses cosine similarity s of L2-normalized projection vectors. For anchor i with positive j and negatives N(i),

L_i = (1 / |N(i)|) * sum_{k in N(i)} max(0, s_ik - s_ij + m)

N(i) is the other 2N − 2 views. The training loss is the mean of L_i. Squared Euclidean distance is not used, and temperature is not used. The lecture triplet is different: it anchors only the first view, uses only cross-view negatives, and hinges squared Euclidean distance. Reported alignment, uniformity, and per-dimension standard deviation are on L2-normalized projection vectors. The same three numbers on the encoder are logged with an `_h` suffix. Uniformity is one log-mean-exp; if the set has more than 2,048 vectors, one seeded subset of that size is used.

`ALLOW_TEST` is false on every config. A normal train or evaluate command cannot open the official test split. The only opt-in is `PART_B_OFFICIAL_TEST=1` together with `python official_test.py --confirm-official-test`.

The twelve proxy configs are the historical search, including temperatures 0.10, 0.20, and 0.50 (`b1_ntxent_t0p10`, `b1_logistic_t0p10`, and the matching triplet margins). They are not the selected full runs. Validation k-NN chose NT-Xent at temperature 0.07. The three 10-epoch batch-256 runs are `b1_full_ntxent_t0p07`, `b1_full_logistic_t0p07`, and `b1_full_triplet_m1p0`.

```bash
python train.py --config b1_full_ntxent_t0p07
python evaluate.py --config b1_full_ntxent_t0p07 --protocol knn --split val
python evaluate.py --config b1_full_ntxent_t0p07 --protocol geometry --split val
python train.py --config probe_b1_full_ntxent_t0p07
```

Alignment of z, then uniformity of z, breaks a tie. After those three validation files exist:

```bash
python search.py --batch-sweep
python train.py --config b1_batch64_ntxent_t0p07
python search.py --select
```

`--batch-sweep` writes batch sizes 64, 128, and 512 for the winning loss (`b1_batch64_ntxent_t0p07`, `b1_batch128_ntxent_t0p07`, `b1_batch512_ntxent_t0p07`). The same batch-64 budget was also run for the other two losses: `b1_batch64_logistic_t0p07` and `b1_batch64_triplet_m1p0`. `--select` writes `results/b1_selected.json`. The selected encoder is `checkpoints/b1_batch64_ntxent_t0p07/encoder.pt`.

CIFAR-100 does not get a new pretraining run. These commands score the batch-256 NT-Xent encoder:

```bash
python evaluate.py --config cifar_eval_b1_full_ntxent_t0p07 --protocol knn --split val
python train.py --config cifar_probe_b1_full_ntxent_t0p07
```

The selected batch-64 encoder has its own transfer configs, `cifar_eval_b1_batch64_ntxent_t0p07` and `cifar_probe_b1_batch64_ntxent_t0p07`. Its Tiny-ImageNet probe is `probe_b1_batch64_ntxent_t0p07`.

## B2. Augmentation ablation

Four candidates: crop, flip, color jitter, and blur. The matrix is each one alone, every pair, and the original recipe (those four plus grayscale). `python ablate.py` requires `results/b1_selected.json`, trains the 11 two-epoch runs, and writes `results/b2_heatmap.csv` and `figures/b2_augmentation_heatmap.png`.

```bash
python ablate.py --configs-only
python ablate.py
python train.py --config b2_selected
python train.py --config probe_b2_selected
python train.py --config cifar_probe_b2_selected
python evaluate.py --config cifar_eval_b2_selected --protocol knn --split val
```

The 11 cells are the two-epoch validation matrix. They were trained with NT-Xent, temperature 0.07, and batch size 64. They are not the final comparison. The 10-epoch Full SimCLR baseline is `b1_batch64_ntxent_t0p07`, encoder `checkpoints/b1_batch64_ntxent_t0p07/encoder.pt`. The 10-epoch Crop Only model is `b2_selected`, encoder `checkpoints/b2_selected/encoder.pt`. Both use that same loss, temperature, and batch size. `--configs-only` before B1 finishes writes the matrix with the fallback settings. Run it again after `--select` so a new matrix uses the winning loss. Do not use that fallback to describe the cells that already finished.

## Official test

The official test evaluation has already been completed. Twenty JSON files are in `results/official_test/`. Files directly under `results/` are validation scores. A validation file and a test file for the same experiment are different measurements. `split` in an export is `val` or `test`. `result_set` is `validation` or `official_test`.

`ALLOW_TEST` is still false in every config. Checking the manifest does not score the test split:

```bash
python official_test.py
```

The only supported way to score the official test split is the opt-in below. It is not part of regenerating the tables. Each test process uses the same Python interpreter that launched `official_test.py`.

```bash
PART_B_OFFICIAL_TEST=1 python official_test.py --confirm-official-test
```

Test files are written to `results/official_test/`. The manifest is `official_test_manifest.json`. The B2 comparison is the two 10-epoch encoders above, including the Tiny-ImageNet probe `probe_b1_batch64_ntxent_t0p07`. The two-epoch cells stay in the manifest as validation evidence and have no test command.

## Complete geometry

`python complete_geometry.py` reads the 32 saved SimCLR checkpoints and writes a second geometry measurement. It uses the validation split, the augmentation recipe stored in each config, and seed 42. It loads `last.ckpt` so the projection head is included, runs in evaluation mode, and does not compute gradients. Linear probes and the CIFAR evaluation-only configs are excluded. It does not open the official test split and does not replace `results/*_geometry_val.json`.

```bash
python complete_geometry.py --dry-run
python complete_geometry.py --experiment b1_full_ntxent_t0p07
python complete_geometry.py
```

The dry run only checks configs and checkpoints. The single-experiment command is the first real measurement. The last command runs all 32. Outputs:

- `results/geometry_complete/<experiment>_geometry_val.json` — alignment, uniformity, and all 128 `z` and 256 `h` coordinate standard deviations
- `results/geometry_complete/geometry_per_dim.csv` — one row per experiment and dimension
- `results/geometry_complete/geometry_summary.csv` — one row per experiment
- `figures/geometry_complete/batch256_losses_per_dim_std.png` — NT-Xent, NT-Logistic, and Margin Triplet at batch 256
- `figures/geometry_complete/augmentation_full_vs_crop_per_dim_std.png` — `b1_batch64_ntxent_t0p07` against `b2_selected`

`python export_results.py` does not merge this directory into the historical summaries.

## Reproducibility

```bash
python record_environment.py
```

That writes `results/environment.json` with the Python, PyTorch, torchvision, and PyTorch Lightning versions, the other installed libraries, the operating system, the accelerator, seed 42, and the source commit. It does not store environment variables or local paths.

TensorBoard event files are in `tb_logs/`, which is gitignored.

```bash
tensorboard --logdir tb_logs
python archive_tb_logs.py --output tb_logs_archive.tar.gz
```

The archive contains only `tb_logs/`. It stops if that tree contains a dataset directory or a `.pt` or `.ckpt` file.

## Where the files are

- `results/` — validation fit summaries, validation k-NN JSON, historical geometry JSON, `b1_trials.csv`, `b1_selected.json`, `b2_heatmap.csv`
- `results/official_test/` — the completed official-test JSON, separate from the validation files
- `results/geometry_complete/` — the later per-dimension geometry, not a replacement for the historical geometry JSON
- `results/b1_final_summary.csv`, `results/b2_final_summary.csv`, `results/cifar_transfer_summary.csv` — validation and official-test scores copied by `python export_results.py`
- `results/environment.json` — library versions from `python record_environment.py`
- `figures/b2_augmentation_heatmap.png` — pairwise scores, with the full recipe drawn beside the matrix
- `figures/b2_augmentation_examples.png` — one training image through the training augmentations, from `python plot_augmentations.py`
- `figures/geometry_complete/` — per-dimension standard-deviation plots, after `python complete_geometry.py`
- `checkpoints/<experiment>/encoder.pt` — encoder weights only, no projection head
- `checkpoints/<experiment>/last.ckpt` — full SimCLR checkpoint, including the projection head; a probe checkpoint is the frozen encoder plus the linear head
- `tb_logs/<timestamp>/<experiment>/` — TensorBoard event files

`val_loss` is the contrastive loss on augmented validation views. It is not the selection metric. TensorBoard also stores positive similarity, negative similarity, alignment, uniformity, and the collapse standard deviation.

```bash
tensorboard --logdir tb_logs
```

## Fresh clone setup

From part_b/:

```bash
mkdir -p ../part_a/dataset
pip install -r requirements.txt
python smoke_test.py
```

## Extracting TensorBoard logs

```bash
tar -xzf tb_logs_archive.tar.gz
tensorboard --logdir tb_logs
```

No retraining or official test evaluation is required to inspect the archived logs.
