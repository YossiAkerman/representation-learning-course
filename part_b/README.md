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

`python search.py --configs-only` writes the 12 proxy configs. `python search.py` trains them and writes `results/b1_trials.csv` plus the three 10-epoch configs.

The grid is NT-Xent and NT-Logistic at temperatures 0.07, 0.10, 0.20, and 0.50, and the margin triplet at margins 0.2, 0.5, 1.0, and 2.0. Batch size is 256. The view is the full SimCLR recipe. Each proxy config sets `PROXY_PER_CLASS = 20`: seed 42 keeps 20 training images from each of the 200 classes (4,000 images) and trains for two epochs. Validation stays the full 10,000-image holdout. The k-NN bank is that same 4,000-image subset. A full retrain sets `PROXY_PER_CLASS = None` and uses all 90,000 training images.

NT-Logistic uses cosine similarity s of L2-normalized projection vectors and temperature tau. For anchor i with positive j and negatives N(i),

L_i = -log sigmoid(s_ij / tau) - mean_{k in N(i)} log sigmoid(-s_ik / tau)

N(i) is the other 2N − 2 views. The positive term is computed once, the negative terms are averaged, and those two results are added with coefficient 1. The training loss is the mean of L_i. Averaging every pair together would give the positive term weight 1 / (2N − 1).

The margin triplet uses cosine similarity s of L2-normalized projection vectors. For anchor i with positive j and negatives N(i),

L_i = (1 / |N(i)|) * sum_{k in N(i)} max(0, s_ik - s_ij + m)

N(i) is the other 2N − 2 views. The training loss is the mean of L_i. Squared Euclidean distance is not used, and temperature is not used. The lecture triplet is different: it anchors only the first view, uses only cross-view negatives, and hinges squared Euclidean distance. Reported alignment, uniformity, and per-dimension standard deviation are on L2-normalized projection vectors. The same three numbers on the encoder are logged with an `_h` suffix. Uniformity is one log-mean-exp; if the set has more than 2,048 vectors, one seeded subset of that size is used.

`ALLOW_TEST` is false on every proxy and ablation config. Official test commands fail until a config chosen from validation sets `ALLOW_TEST = True`.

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

If the full recipe wins the heatmap, `b2_selected` points at the B1 encoder and does not train again. `--configs-only` before B1 finishes writes the matrix with NT-Xent, temperature 0.10, and batch 256, and records that fallback in `SELECTION_SOURCE`. Run it again after `--select` so the cells use the winning loss.

## Where the files are

- `results/` — fit summaries, k-NN JSON, geometry JSON, `b1_trials.csv`, `b1_selected.json`, `b2_heatmap.csv`
- `figures/b2_augmentation_heatmap.png` — pairwise scores, with the full recipe drawn beside the matrix
- `checkpoints/<experiment>/last.ckpt` and `encoder.pt` — one directory per run
- `tb_logs/<timestamp>/<experiment>/` — TensorBoard

`val_loss` is the contrastive loss on augmented validation views. It is not the selection metric. TensorBoard also stores positive similarity, negative similarity, alignment, uniformity, and the collapse standard deviation.

```bash
tensorboard --logdir tb_logs
```
