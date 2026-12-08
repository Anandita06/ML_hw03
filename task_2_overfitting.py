"""
Task 2: Overfitting Analysis & Regularization
- Deliberately overfits a high-capacity CNN (base_channels=96, fc_dim=512) on CIFAR-10.
- Computationally detects the overfitting onset epoch.
- Compares Dropout (p=0.5) vs. Weight Decay (lambda=1e-3) on identical splits.
"""

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import (
    set_seed, get_device, CIFAR_CNN,
    model_stats, run_epoch, train_model
)

SEED = 42
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_task2_loaders(batch_size=128, val_split=0.2, seed=SEED):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    full_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=tf)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=tf)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(full_train))
    n_val = int(len(full_train) * val_split)
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_train, val_idx), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def detect_overfitting_onset(val_losses, train_accs, val_accs, loss_delta=0.05, gap_delta=0.10):
    best_val_loss = float("inf")
    for idx, (v_loss, tr_acc, va_acc) in enumerate(zip(val_losses, train_accs, val_accs)):
        if v_loss < best_val_loss:
            best_val_loss = v_loss
        gap = tr_acc - va_acc
        if (v_loss > best_val_loss + loss_delta) and (gap > gap_delta):
            return idx + 1
    return None


def main():
    set_seed(SEED)
    device = get_device()

    train_loader, val_loader, test_loader = get_task2_loaders(batch_size=128, val_split=0.2, seed=SEED)
    epochs = 15
    lr = 5e-4
    loss_fn = nn.CrossEntropyLoss()

    configs = [
        {"label": "Large CNN (No Reg)", "p_drop": 0.0, "weight_decay": 0.0, "color": "#d62728"},
        {"label": "Large CNN + Dropout (p=0.5)", "p_drop": 0.5, "weight_decay": 0.0, "color": "#1f77b4"},
        {"label": "Large CNN + Weight Decay (1e-3)", "p_drop": 0.0, "weight_decay": 1e-3, "color": "#2ca02c"},
    ]

    results = {}

    for cfg in configs:
        set_seed(SEED)
        model = CIFAR_CNN(base_channels=96, kernel_size=3, fc_dim=512, p_drop=cfg["p_drop"])
        n_params, mem_mb = model_stats(model)
        print(f"\n=== Training {cfg['label']} | Params: {n_params:,} ({mem_mb:.2f} MB) ===")

        hist = train_model(
            model, train_loader, val_loader,
            device=device, epochs=epochs, lr=lr, weight_decay=cfg["weight_decay"], verbose=True
        )
        test_loss, test_acc = run_epoch(model, test_loader, loss_fn, device, optimizer=None)
        onset_ep = detect_overfitting_onset(hist["val_loss"], hist["train_acc"], hist["val_acc"])
        final_gap = hist["train_acc"][-1] - hist["val_acc"][-1]

        print(f"-> Overfitting Onset Epoch: {onset_ep} | Final Gen Gap: {final_gap:.4f} | 10k Test Acc: {test_acc:.4f}")

        results[cfg["label"]] = {
            "params": n_params,
            "mem_mb": mem_mb,
            "overfit_epoch": onset_ep,
            "final_gen_gap": final_gap,
            "test_acc": test_acc,
            "hist": hist,
            "color": cfg["color"]
        }

    with open("results/task2_overfitting_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot 2x2 Comparison Grid with clean non-overlapping legend
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ep_range = range(1, epochs + 1)

    for label, res in results.items():
        h = res["hist"]
        c = res["color"]
        axes[0, 0].plot(ep_range, h["train_loss"], "-o", markersize=3, color=c, label=label)
        axes[0, 1].plot(ep_range, h["val_loss"], "-o", markersize=3, color=c, label=label)
        if res["overfit_epoch"] is not None:
            ep = res["overfit_epoch"]
            axes[0, 1].axvline(ep, color=c, linestyle="--", alpha=0.65, label=f"{label} onset (ep {ep})")

        axes[1, 0].plot(ep_range, h["train_acc"], "-o", markersize=3, color=c, label=label)
        axes[1, 1].plot(ep_range, h["val_acc"], "-o", markersize=3, color=c, label=label)

    titles = [
        ("Training Loss vs. Epochs", "Cross-Entropy Loss (nats)"),
        ("Validation Loss vs. Epochs (Overfitting Onset)", "Cross-Entropy Loss (nats)"),
        ("Training Accuracy vs. Epochs", "Accuracy (0–1)"),
        ("Validation Accuracy vs. Epochs", "Accuracy (0–1)")
    ]

    for idx, (ax, (title, ylabel)) in enumerate(zip(axes.flat, titles)):
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if idx == 1:
            ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
        else:
            ax.legend(loc="best", fontsize=8.2, framealpha=0.92)

    plt.tight_layout()
    plt.savefig("results/task2_overfitting_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\nSaved results/task2_overfitting_results.json and results/task2_overfitting_comparison.png")


if __name__ == "__main__":
    main()