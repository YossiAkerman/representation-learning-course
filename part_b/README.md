# Part B: SimCLR losses and augmentation ablation

Contrastive pretraining on Tiny-ImageNet, then a linear probe and a CIFAR-100 transfer check. The encoder is the same 64×64 stack as Part A. The projector is not saved. Run every command from this directory.

```bash
pip install -r requirements.txt
python smoke_test.py
```

`dataset/` is the Hugging Face and CIFAR cache. It is gitignored. Seed 42 holds out 50 images per class. The official test split is not used to choose a hyperparameter.

## Shared training budget

Every comparable pretraining run uses latent size 256, a projection head of width 128 with a hidden layer of width 512, Adam at learning rate 0.001, and seed 42. Proxy runs last 2 epochs. Full runs and linear probes last 10 epochs. Probes use batch size 128 and a frozen encoder. k-NN is cosine similarity on clean `h`, with `k = 20`.

## B1. Contrastive losses

`python search.py --configs-only` writes the 12 proxy configs. `python search.py` trains them and writes `results/b1_trials.csv` plus the three 10-epoch configs. A finished proxy is skipped when its fit summary, `encoder.pt`, `results/<name>_knn_val.json`, and `results/<name>_geometry_val.json` all match that run. A partial run continues at the first missing stage. `results/<name>_knn_val_f100.json` is the full-run k-NN file and does not mark a proxy complete. Official test stays closed.

The grid is NT-Xent and NT-Logistic at temperatures 0.07, 0.10, 0.20, and 0.50, and the margin triplet at margins 0.2, 0.5, 1.0, and 2.0. Batch size is 256. The view is the full SimCLR recipe. Each proxy config sets `PROXY_PER_CLASS = 20`: seed 42 keeps 20 training images from each of the 200 classes (4,000 images) and trains for two epochs. Validation stays the full 10,000-image holdout. The k-NN bank is that same 4,000-image subset. A full retrain sets `PROXY_PER_CLASS = None` and uses all 90,000 training images.

NT-Logistic uses cosine similarity s of L2-normalized projection vectors and temperature tau. For anchor i with positive j and negatives N(i),

L_i = -log sigmoid(s_ij / tau) - mean_{k in N(i)} log sigmoid(-s_ik / tau)

N(i) is the other 2N − 2 views. The positive term is computed once, the negative terms are averaged, and those two results are added with coefficient 1. The training loss is the mean of L_i. Averaging every pair together would give the positive term weight 1 / (2N − 1).

The margin triplet uses cosine similarity s of L2-normalized projection vectors. For anchor i with positive j and negatives N(i),

L_i = (1 / |N(i)|) * sum_{k in N(i)} max(0, s_ik - s_ij + m)

N(i) is the other 2N − 2 views. The training loss is the mean of L_i. Squared Euclidean distance is not used, and temperature is not used. The lecture triplet is different: it anchors only the first view, uses only cross-view negatives, and hinges squared Euclidean distance. Reported alignment, uniformity, and per-dimension standard deviation are on L2-normalized projection vectors. The same three numbers on the encoder are logged with an `_h` suffix. Uniformity is one log-mean-exp; if the set has more than 2,048 vectors, one seeded subset of that size is used.

`ALLOW_TEST` is false on every config. A normal train or evaluate command cannot open the official test split. The only opt-in is `PART_B_OFFICIAL_TEST=1` together with `python official_test.py --confirm-official-test`.

```bash
python train.py --config b1_full_ntxent_t0p10
python evaluate.py --config b1_full_ntxent_t0p10 --protocol knn --split val
python evaluate.py --config b1_full_ntxent_t0p10 --protocol geometry --split val
python train.py --config probe_b1_full_ntxent_t0p10
```

The config name follows the selected temperature or margin. Validation k-NN chooses it. Alignment of z, then uniformity of z, breaks a tie. After the three full runs have those validation files:

```bash
python search.py --batch-sweep
python train.py --config b1_batch64_ntxent_t0p10
python search.py --select
```

`--batch-sweep` writes batch sizes 64, 128, and 512 for the winning loss. `--select` includes the batch-256 full run and writes `results/b1_selected.json`.

CIFAR-100 does not get a new pretraining run.

```bash
python evaluate.py --config cifar_eval_b1_full_ntxent_t0p10 --protocol knn --split val
python train.py --config cifar_probe_b1_full_ntxent_t0p10
```

Official test, only for a selected full run or probe:

```bash
python evaluate.py --config b1_full_ntxent_t0p10 --protocol knn --split test
python train.py --config probe_b1_full_ntxent_t0p10 --test
```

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

Official test evaluation stays off. `ALLOW_TEST` is false in the configs. `python official_test.py` only checks the fixed manifest and prints the commands. It does not score the test split.

```bash
python official_test.py
PART_B_OFFICIAL_TEST=1 python official_test.py --confirm-official-test
```

The second command is the opt-in. Test files are written to `results/official_test/`, separate from the validation JSON. The manifest is `official_test_manifest.json`. Its B2 comparison is the two 10-epoch encoders above. The two-epoch cells stay in the manifest as validation evidence and have no test command. Each test command is started with the same Python interpreter that launched `official_test.py`. The Tiny-ImageNet probe `probe_b1_batch64_ntxent_t0p07` is included when `checkpoints/probe_b1_batch64_ntxent_t0p07/last.ckpt` is a frozen probe of the batch-64 encoder. A missing checkpoint leaves that one entry blocked.

## Where the files are

- `results/` — fit summaries, k-NN JSON, geometry JSON, `b1_trials.csv`, `b1_selected.json`, `b2_heatmap.csv`
- `results/b1_final_summary.csv`, `results/b2_final_summary.csv`, `results/cifar_transfer_summary.csv` — scores copied from those files by `python export_results.py`
- `figures/b2_augmentation_heatmap.png` — pairwise scores, with the full recipe drawn beside the matrix
- `figures/b2_augmentation_examples.png` — one training image through the training augmentations, from `python plot_augmentations.py`
- `checkpoints/<experiment>/last.ckpt` and `encoder.pt` — one directory per run
- `tb_logs/<timestamp>/<experiment>/` — TensorBoard

`val_loss` is the contrastive loss on augmented validation views. It is not the selection metric. TensorBoard also stores positive similarity, negative similarity, alignment, uniformity, and the collapse standard deviation.

```bash
tensorboard --logdir tb_logs
```
