# CIFAR-10: MLPs, CNNs, Regularization, and Augmentation

Experiments for a machine-learning course project on how neural-network architecture and training choices affect image classification, generalization, and interpretability. The project uses the CIFAR-10 dataset: 60,000 color images across 10 classes (50,000 training and 10,000 test images).

## Repository contents

```text
.
├── commons.py                     # Shared models, data loading, and training helpers
├── task_1_mlp_vs_cnn.py            # Cross-validation and MLP/CNN comparison
├── task_2_overfitting.py           # Overfitting and regularization experiment
├── task_3_augmentation.py          # Augmentation experiment and confusion matrices
├── task_4_hybrid.py                # Hybrid model and comparison
├── models/                         # Saved model state dictionaries
└── results/                        # JSON metrics and generated figures
```

CIFAR-10 is not tracked in this repository. Download it from the [official CIFAR-10 page](https://cave.cs.toronto.edu/kriz/cifar.html), or let the scripts download it through `torchvision` on first run.

## Results at a glance

| Experiment | Model / setup | Test accuracy | Key finding |
|---|---|---:|---|
| Task 1 | MLP, 1,707,274 parameters | 53.89% | Fast per epoch, but flattening loses image structure |
| Task 1 | CNN, 1,422,218 parameters | 76.83% | 3-fold CV selected this model over the MLP |
| Task 2 | Large CNN, no regularization | 76.66% | Overfitting detected at epoch 6 |
| Task 2 | Large CNN + dropout (`p=0.5`) | 77.35% | Best test accuracy among the regularization runs; onset at epoch 9 |
| Task 2 | Large CNN + weight decay (`1e-3`) | 76.51% | Lowest final validation loss; onset at epoch 8 |
| Task 3 | CNN with natural augmentations | 78.34% | Crop, rotation, resize, and horizontal flip improve on the Task 1 baseline |
| Task 3 | CNN with vertical flips included | 68.82% | Vertical flipping hurts performance on this dataset |
| Task 4 | Hybrid CNN + MLP, 726,458 parameters | 78.68% | Combines local convolutional features and coarse global context |

These are results from the saved runs, not multi-seed estimates. Training durations and some comparisons differ by task: Task 1 trains for 12 epochs on all 50,000 training images, Task 2 uses a 40,000/10,000 train/validation split, and Tasks 3–4 train for 15 epochs. Treat small accuracy differences as observations from these runs, not evidence of statistical significance.

## Experiments

### Task 1 — MLP vs. CNN

A 3-fold cross-validation search compares four MLP configurations and four CNN configurations. The selected MLP uses hidden dimensions `(512, 256)` and learning rate `3e-4`; the selected CNN uses 64 base channels, a 3×3 kernel, a 256-unit fully connected layer, and learning rate `5e-4`. The selected models reach 53.89% and 76.83% test accuracy, respectively.

The CNN uses fewer trainable parameters (1.42M vs. 1.71M) and less static parameter memory (5.43 MB vs. 6.51 MB), but takes longer per epoch in the recorded CPU runs. First-layer visualizations contrast the MLP’s full-image weights with the CNN’s local 3×3 filters.

<img src="results/task1_learning_curves.png" alt="Task 1 training curves" width="700">

<img src="results/task1_weights.png" alt="Task 1 first-layer weights" width="700">

### Task 2 — Overfitting and regularization

A larger CNN (3,984,074 parameters) is trained for 15 epochs. The overfitting detector marks onset when validation loss rises more than 0.05 above its previous minimum and the train–validation accuracy gap exceeds 0.10. By this rule, onset occurs at epoch 6 without regularization, epoch 9 with dropout, and epoch 8 with weight decay. Dropout gives the highest test accuracy in this run; weight decay gives the lowest final validation loss.

<img src="results/task2_overfitting_comparison.png" alt="Task 2 regularization comparison" width="700">

### Task 3 — Data augmentation

The Task 1 CNN is compared without augmentation and with two augmentation policies. Natural augmentations (random crop, rotation, resized crop, and horizontal flip) reach 78.34%, compared with 76.83% for the unaugmented baseline. Adding vertical flips lowers accuracy to 68.82%. The saved confusion matrices compare class-level recall for the baseline and natural-augmentation models.

<img src="results/task3_augmentation_examples.png" alt="Task 3 augmentation examples" width="700">

<img src="results/task3_confusion_matrices.png" alt="Task 3 normalized confusion matrices" width="700">

### Task 4 — Hybrid CNN + MLP

The hybrid model has parallel branches: a CNN extracts local spatial features, while an average-pooled MLP branch preserves coarse global image layout. Their 128-dimensional representations are concatenated and passed to a classifier. It reaches 78.68% test accuracy with 726,458 parameters. In the recorded run, this is close to the naturally augmented CNN’s 78.34%, with fewer parameters but longer CPU training time per epoch.

<img src="results/task4_architecture_diagram.png" alt="Task 4 hybrid architecture" width="700">

<img src="results/task4_comparison.png" alt="Task 4 model comparison" width="700">

## Setup

Use Python with `pip`. From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy scikit-learn matplotlib
```

The `.venv` folder is local to your machine and is ignored by Git; recreate it with the commands above.

PyTorch automatically uses CUDA when available; otherwise, the scripts run on CPU. Training—especially the cross-validation search and larger CNN runs—can take a while.

## Run the experiments

Run commands from the project root. The scripts download CIFAR-10 through `torchvision` to `./data` when it is not already present.

```powershell
python task_1_mlp_vs_cnn.py
python task_2_overfitting.py
python task_3_augmentation.py
python task_4_hybrid.py
```

Run Task 1 before Task 3: Task 3 loads `models/task1_best_cnn.pt`. Task 1 also writes its cross-validation and final-comparison metrics to `results/`. Each task saves its metrics and figures there; Tasks 1, 3, and 4 also save model weights under `models/`.

Task 1 evaluates the test set during training to record learning curves, but uses its cross-validation results to select hyperparameters. For rigorous model selection, avoid using those per-epoch test metrics to make further training decisions.
