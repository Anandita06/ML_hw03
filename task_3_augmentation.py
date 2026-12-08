"""
Task 3: Data Augmentation & Confusion Matrix Analysis
- Visualizes individual augmentations (crop, rotation, zoom/resize, horizontal & vertical flips).
- Evaluates the saved Task 1 baseline CNN (models/task1_best_cnn.pt) directly.
- Retrains the Task 1 best CNN with:
    1) All augmentations (including vertical flip)
    2) Natural augmentations (excluding vertical flip)
- Compares test accuracy and plots side-by-side normalized confusion matrices.
"""

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import set_seed, get_device, CIFAR_CNN, run_epoch, train_model

SEED = 42
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Winning Task 1 CNN hyperparameters
BEST_CNN_CFG = {
    "base_channels": 64,
    "kernel_size": 3,
    "fc_dim": 256,
    "lr": 5e-4,
}


def get_aug_loaders(augment_mode="natural", batch_size=128):
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    if augment_mode == "all":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    elif augment_mode == "natural":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    else:
        train_tf = test_tf

    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=batch_size, shuffle=False)
    )


def visualize_augmentations(save_path="results/task3_augmentation_examples.png"):
    set_seed(SEED)
    raw_ds = datasets.CIFAR10(root="./data", train=True, download=True)
    img, label_idx = raw_ds[7]

    aug_list = [
        ("Original Image", transforms.Compose([])),
        ("Random Crop (pad=4)", transforms.RandomCrop(32, padding=4)),
        ("Random Rotation (±20°)", transforms.RandomRotation(degrees=(20, 20))),
        ("Zoom / Resize (0.75x)", transforms.RandomResizedCrop(32, scale=(0.75, 0.75))),
        ("Horizontal Flip", transforms.RandomHorizontalFlip(p=1.0)),
        ("Vertical Flip", transforms.RandomVerticalFlip(p=1.0)),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(15, 3.0))
    for ax, (title, tf) in zip(axes, aug_list):
        ax.imshow(tf(img))
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.suptitle(
        f"Demonstration of Individual Data Augmentations (Class: {CIFAR10_CLASSES[label_idx]})",
        fontsize=11, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved augmentation demo to {save_path}")


def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def main():
    set_seed(SEED)
    device = get_device()
    visualize_augmentations()

    loss_fn = nn.CrossEntropyLoss()
    train_clean_loader, test_loader = get_aug_loaders(augment_mode="none", batch_size=128)

    # Load saved Task 1 best CNN weights directly and evaluate baseline metrics
    baseline_cnn = CIFAR_CNN(
        base_channels=BEST_CNN_CFG["base_channels"],
        kernel_size=BEST_CNN_CFG["kernel_size"],
        fc_dim=BEST_CNN_CFG["fc_dim"]
    ).to(device)
    baseline_cnn.load_state_dict(torch.load("models/task1_best_cnn.pt", map_location=device))

    _, no_aug_train_acc = run_epoch(baseline_cnn, train_clean_loader, loss_fn, device, optimizer=None)
    _, no_aug_test_acc = run_epoch(baseline_cnn, test_loader, loss_fn, device, optimizer=None)
    y_true, y_pred_no_aug = get_predictions(baseline_cnn, test_loader, device)
    print(f"Loaded Baseline CNN (Task 1) | Train Acc: {no_aug_train_acc:.4f} | 10k Test Acc: {no_aug_test_acc:.4f}")

    epochs = 15
    aug_results = {
        "no_aug": {
            "test_acc": no_aug_test_acc,
            "train_acc": no_aug_train_acc
        }
    }

    y_pred_natural = None

    for mode, label in [("all", "All Augmentations (incl. Vertical Flip)"),
                        ("natural", "Natural Augmentations (excl. Vertical Flip)")]:
        set_seed(SEED)
        train_loader, eval_loader = get_aug_loaders(augment_mode=mode, batch_size=128)
        model = CIFAR_CNN(
            base_channels=BEST_CNN_CFG["base_channels"],
            kernel_size=BEST_CNN_CFG["kernel_size"],
            fc_dim=BEST_CNN_CFG["fc_dim"]
        )
        print(f"\n=== Training CNN with {label} ===")
        hist = train_model(
            model, train_loader, eval_loader,
            device=device, epochs=epochs, lr=BEST_CNN_CFG["lr"], verbose=True
        )
        _, test_acc = run_epoch(model, eval_loader, loss_fn, device, optimizer=None)
        print(f"-> {label} | 10k Test Acc: {test_acc:.4f} (Baseline No-Aug: {no_aug_test_acc:.4f})")

        aug_results[mode] = {
            "label": label,
            "test_acc": test_acc,
            "hist": hist
        }

        if mode == "natural":
            torch.save(model.state_dict(), "models/task3_aug_natural.pt")
            _, y_pred_natural = get_predictions(model, eval_loader, device)

    report_dict = classification_report(y_true, y_pred_natural, target_names=CIFAR10_CLASSES, output_dict=True)
    aug_results["natural_classification_report"] = report_dict
    with open("results/task3_augmentation_results.json", "w") as f:
        json.dump(aug_results, f, indent=2)

    # Plot side-by-side Confusion Matrices with increased wspace so labels never overlap
    cm_no = confusion_matrix(y_true, y_pred_no_aug, normalize="true") * 100
    cm_aug = confusion_matrix(y_true, y_pred_natural, normalize="true") * 100

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    plt.subplots_adjust(wspace=0.35)

    for ax, cm, title in [
        (axes[0], cm_no, f"Without Augmentation (Test Acc: {no_aug_test_acc:.2%})"),
        (axes[1], cm_aug, f"With Natural Augmentation (Test Acc: {aug_results['natural']['test_acc']:.2%})"),
    ]:
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(CIFAR10_CLASSES, fontsize=8.5)
        ax.set_xlabel("Predicted Class", fontsize=10)
        ax.set_ylabel("True Class", fontsize=10)

        for i in range(10):
            for j in range(10):
                val = cm[i, j]
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="white" if val > 50 else "black", fontsize=7.5)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.80, pad=0.03, label="Row-Normalized Recall (%)")
    plt.savefig("results/task3_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\nSaved results/task3_augmentation_results.json and results/task3_confusion_matrices.png")


if __name__ == "__main__":
    main()