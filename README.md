# CIFAR-10: MLPs, CNNs, Regularization, and Augmentation

Experiments for a machine-learning course (Machine Learning for Neuroscience and Neural Networks, assignment h3_03) on how neural-network architecture and training choices affect image classification, generalization, and interpretability. The project uses the CIFAR-10 dataset: 60,000 color images across 10 classes (50,000 training and 10,000 test images).

Each task has a main script that trains the models. Tasks 1–4 also have an *extras* script added after review. The extras scripts load the saved models and add measurements, figures and controls. They do not retrain or overwrite the original results, except for the two new training runs: `task_2_size_baseline.py` and `task_4_ablation.py`.

## Repository contents

```text
.
├── commons.py                 # Shared data loading, MLP/CNN definitions, training loop, model statistics
│
├── task_1_mlp_vs_cnn.py       # Task 1: 3-fold CV hyperparameter search, final MLP and CNN, learning curves
├── task_1_extras.py           # Task 1: FLOPs, training memory, compute-only timing, sample SDs,
│                              #         full weight plots, feature maps, shift-robustness test (no retraining)
├── task_2_overfitting.py      # Task 2: large CNN without / with dropout / with weight decay, overfitting detector
├── task_2_size_baseline.py    # Task 2: base CNN on the identical 40k/10k split (effect of model size)
├── task_3_augmentation.py     # Task 3: augmented retraining, confusion matrices, classification report
├── task_3_aug_figure.py       # Task 3: augmentation figure with the exact training transforms (no training)
├── task_4_hybrid.py           # Task 4: dual-branch hybrid CNN + MLP, architecture diagram
├── task_4_extras.py           # Task 4: accuracy / FLOPs / memory / timing comparison, denormal-weight check
├── task_4_ablation.py         # Task 4: CNN-branch-only and MLP-branch-only ablations
│
├── models/                    # Saved state dictionaries (loaded by the extras scripts and Task 3)
└── results/                   # JSON metrics and figures
```

CIFAR-10 is not tracked in this repository. The scripts download it through `torchvision` into `./data` on first run. You can also get it from the [official CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html).

## Results at a glance

| Task | Model / setup | Params | Test accuracy | Key finding |
|---|---|---:|---:|---|
| 1 | MLP, hidden (512, 256) | 1,707,274 | 53.89% | 3.4 MFLOPs/image, 27.9 MB training memory; flattening discards spatial structure |
| 1 | CNN, 64→128→256 channels, 3×3 | 1,422,218 | 76.83% | +22.94 pp with fewer parameters, but 23.8× more FLOPs and 4.3× more training memory |
| 2 | Base CNN, 40k/10k split, no regularization | 1,422,218 | 75.69% | Overfitting onset at epoch 9 |
| 2 | Large CNN, no regularization | 3,984,074 | 76.66% | Onset 3 epochs earlier (epoch 6): larger models memorize sooner |
| 2 | Large CNN + dropout (p = 0.5) | 3,984,074 | 77.35% | Onset epoch 9; lowest minimum validation loss, best accuracy |
| 2 | Large CNN + weight decay (1e-3) | 3,984,074 | 76.51% | Onset epoch 8; lowest final validation loss |
| 3 | CNN + natural augmentation | 1,422,218 | 78.34% | +1.51 pp over the unaugmented CNN; no overfitting in 15 epochs |
| 3 | CNN + augmentation incl. vertical flip | 1,422,218 | 68.82% | −9.52 pp vs. natural augmentation: test images are never upside down |
| 4 | Hybrid CNN + MLP | 726,458 | 78.68% | Matches the augmented CNN with 49% fewer parameters and half the FLOPs |
| 4 | Ablation: CNN branch only | 480,314 | 78.04% | Carries almost all of the hybrid's accuracy |
| 4 | Ablation: MLP branch only | 247,562 | 49.38% | Global-context branch adds at most +0.64 pp to the hybrid |

All results come from single runs with seed 42, so treat differences below about 1 percentage point as observations, not statistically significant effects. Training durations and data differ between tasks: Task 1 trains for 12 epochs on all 50,000 training images, Task 2 uses a 40,000/10,000 train/validation split for 15 epochs, and Tasks 3–4 train for 15 epochs on all 50,000 images.

## Experiments

### Task 1: MLP vs. CNN

A 3-fold cross-validation search (8 epochs per fold) compares four MLP and four CNN configurations (full grid in `results/task1_cv_appendix.json`). The selected models are retrained for 12 epochs on the full training set and evaluated once on the test set. The test set is also logged each epoch for the learning curves, but no selection decision uses it.

`task_1_extras.py` measures costs that do not depend on machine load: forward FLOPs per image; training memory at batch 128 (weights + gradients + Adam moments + the activations autograd stores, measured with saved-tensor hooks); and compute-only time per training step. It also adds an interpretability analysis and a translation-robustness test.

| | MLP | CNN |
|---|---:|---:|
| 3-fold CV accuracy (mean ± sample SD) | 52.45% ± 0.87% | 74.50% ± 0.22% |
| Test accuracy | 53.89% | 76.83% |
| Forward MFLOPs per image | 3.4 | 81.1 |
| Training memory, batch 128 | 27.9 MB | 121.3 MB |
| Accuracy kept after a 4-pixel shift | 74.1% | 84.6% |

<img src="results/task1_learning_curves.png" alt="Task 1 learning curves" width="700">

<img src="results/task1_weights_full.png" alt="All 64 CNN first-layer filters and 16 MLP first-layer units" width="700">

<img src="results/task1_feature_maps.png" alt="CNN first-layer feature maps for a test image" width="700">

<img src="results/task1_shift_robustness.png" alt="Accuracy on shifted test images" width="600">

### Task 2: Overfitting and regularization

Overfitting onset is the first epoch at which validation loss exceeds its running minimum by more than 0.05 nats **and** the train–validation accuracy gap exceeds 10 pp. `task_2_size_baseline.py` trains the base CNN with the same split, seed, optimizer and epochs as the large CNN, so the effect of model size can be isolated.

<img src="results/task2_size_comparison.png" alt="Base vs. large CNN" width="700">

<img src="results/task2_overfitting_comparison.png" alt="Dropout vs. weight decay on the large CNN" width="600">

### Task 3: Data augmentation

The Task 1 CNN is retrained for 15 epochs with natural augmentations: `RandomCrop(32, padding=4)`, `RandomRotation(15)`, `RandomResizedCrop(32, scale=(0.8, 1.0))` and `RandomHorizontalFlip()`. A second run adds `RandomVerticalFlip()`. `task_3_aug_figure.py` shows each transform with exactly these parameters.

<img src="results/task3_augmentation_examples_v2.png" alt="Training augmentations" width="600">

<img src="results/task3_confusion_matrices.png" alt="Confusion matrices with and without augmentation" width="700">

### Task 4: Hybrid CNN + MLP

The two branches run in parallel. A narrow CNN branch (48→96→144 channels) extracts local features, and an MLP branch on a 2×2 average-pooled 16×16 image captures the coarse global color layout. The two 128-dimensional embeddings are concatenated and classified (15 epochs, crop + horizontal flip, Adam lr = 7e-4, weight decay = 1e-4).

<img src="results/task4_architecture_diagram.png" alt="Hybrid architecture" width="700">

<img src="results/task4_comparison_v2.png" alt="MLP vs. CNN vs. hybrid: accuracy, parameters, FLOPs, time" width="700">

<img src="results/task4_ablation.png" alt="Ablation of the hybrid's branches" width="650">

**The training-speed result is a numerical artifact.** During the original run the hybrid's epochs were slower than the CNN's, even though it needs half the FLOPs. Weight decay had driven 10.7% of its weights to *denormal* floating-point values, which CPUs process very slowly. With `torch.set_flush_denormal(True)`, a hybrid training step takes 99 ms vs. 168 ms for the CNN. `task_4_extras.py` measures both cases.

## Setup

Use Python with `pip`. From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy scikit-learn matplotlib
```

PyTorch uses CUDA automatically when it is available; otherwise the scripts run on CPU. The reported results were produced on CPU with PyTorch 2.15.0 (8 threads).

## Run the experiments

Run all commands from the project root.

**Main experiments** (these train models and overwrite their own results; CPU times are approximate):

```powershell
python task_1_mlp_vs_cnn.py      # ~1.5–2 hours (cross-validation of 8 configurations)
python task_2_overfitting.py     # ~3 hours
python task_3_augmentation.py    # ~1 hour; needs models/task1_best_cnn.pt from Task 1
python task_4_hybrid.py          # ~30 minutes
```

**Extras** (load saved models; only the last two train new models):

```powershell
python task_1_extras.py          # ~10 minutes, no training
python task_3_aug_figure.py      # seconds, no training
python task_4_extras.py          # ~10 minutes, no training; imports task_1_extras.py
python task_2_size_baseline.py   # trains the base CNN on the Task 2 split, ~20–40 minutes
python task_4_ablation.py        # trains both single-branch models, ~30 minutes
                                 # (--which cnn | mlp | both)
```

Each script prints a sanity check or summary and saves its metrics (`.json`) and figures (`.png`) to `results/`.

## Reproducibility notes

- Every script calls `set_seed(42)` before each model is created. On the same machine, PyTorch version and thread count, a full rerun should reproduce the numbers closely. Bit-identical results are not guaranteed: the code doesn't enable `torch.use_deterministic_algorithms`, and other hardware or library versions can change the last digits.
- Wall-clock epoch times stored in the JSON files include data loading and the evaluation pass, and varied by up to 2–3× with machine load. Use the FLOPs and compute-only timings from the extras scripts to compare costs.
- Rerunning `task_1_mlp_vs_cnn.py` overwrites `models/task1_best_*.pt`, which Task 3 and the extras scripts load. Rerun the dependent scripts afterwards.
