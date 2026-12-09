"""
Task 2 addition: effect of MODEL SIZE on overfitting.

Trains the Task 1 base CNN (base_channels=64, fc_dim=256, 1.42M params, no regularisation)
on EXACTLY the same 40k/10k split, seed, optimiser, lr and epochs as the large CNN
in task_2_overfitting.py, then compares it with the saved large-CNN run.
Does NOT retrain the three existing Task 2 models (reads results/task2_overfitting_results.json).

Run from the project root:
    python task_2_size_baseline.py
Outputs:
    results/task2_size_baseline.json
    results/task2_size_comparison.png
"""

import json

import numpy as np
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import set_seed, get_device, CIFAR_CNN, model_stats, run_epoch, train_model
from task_2_overfitting import get_task2_loaders, detect_overfitting_onset, SEED

EPOCHS = 15
LR = 5e-4


def main():
    set_seed(SEED)
    device = get_device()
    train_loader, val_loader, test_loader = get_task2_loaders(batch_size=128, val_split=0.2, seed=SEED)

    set_seed(SEED)
    model = CIFAR_CNN(base_channels=64, kernel_size=3, fc_dim=256, p_drop=0.0)
    n_params, mem_mb = model_stats(model)
    print(f"\n=== Base CNN (No Reg) | Params: {n_params:,} ({mem_mb:.2f} MB) ===")
    hist = train_model(model, train_loader, val_loader, device=device,
                       epochs=EPOCHS, lr=LR, weight_decay=0.0, verbose=True)
    _, test_acc = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
    onset = detect_overfitting_onset(hist["val_loss"], hist["train_acc"], hist["val_acc"])

    base = {
        "params": n_params, "mem_mb": mem_mb, "overfit_epoch": onset,
        "final_gen_gap": hist["train_acc"][-1] - hist["val_acc"][-1],
        "test_acc": test_acc, "hist": hist,
    }
    with open("results/task2_size_baseline.json", "w") as f:
        json.dump(base, f, indent=2)

    with open("results/task2_overfitting_results.json") as f:
        large = json.load(f)["Large CNN (No Reg)"]

    runs = {
        f"Base CNN ({base['params'] / 1e6:.2f}M params)": (base, "#ff7f0e"),
        f"Large CNN ({large['params'] / 1e6:.2f}M params)": (large, "#d62728"),
    }

    # ---- summary table ----
    print("\nModel                       | min val loss (ep) | onset | gap@onset | final train/val acc | final val loss | test acc")
    for name, (r, _) in runs.items():
        h = r["hist"]
        i_min = int(np.argmin(h["val_loss"]))
        on = r["overfit_epoch"]
        gap_on = (h["train_acc"][on - 1] - h["val_acc"][on - 1]) * 100 if on else float("nan")
        print(f"{name:28s}| {h['val_loss'][i_min]:.4f} ({i_min + 1:2d})     | {on}     | {gap_on:+.2f} pp | "
              f"{h['train_acc'][-1] * 100:.2f}% / {h['val_acc'][-1] * 100:.2f}%   | {h['val_loss'][-1]:.4f}         | "
              f"{r['test_acc'] * 100:.2f}%")

    # ---- figure: same 4 panels as Task 2 + generalisation gap ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, (r, c) in runs.items():
        h = r["hist"]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "--", color=c, label=f"{name} train")
        axes[0].plot(ep, h["val_loss"], "-o", ms=3, color=c, label=f"{name} val")
        axes[1].plot(ep, np.array(h["train_acc"]) * 100, "--", color=c, label=f"{name} train")
        axes[1].plot(ep, np.array(h["val_acc"]) * 100, "-o", ms=3, color=c, label=f"{name} val")
        gap = (np.array(h["train_acc"]) - np.array(h["val_acc"])) * 100
        axes[2].plot(ep, gap, "-o", ms=3, color=c, label=name)
        if r["overfit_epoch"]:
            for ax in axes:
                ax.axvline(r["overfit_epoch"], color=c, ls=":", alpha=0.7)
    axes[2].axhline(10, color="grey", ls="--", lw=1, label="10 pp gap threshold")
    axes[0].set(title="Loss vs. epochs", xlabel="Epoch", ylabel="Cross-entropy (nats)")
    axes[1].set(title="Accuracy vs. epochs", xlabel="Epoch", ylabel="Accuracy (%)")
    axes[2].set(title="Generalisation gap (train − val acc)", xlabel="Epoch", ylabel="Gap (pp)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    plt.suptitle("Effect of model size on overfitting (same 40k/10k split, seed, lr=5e-4, no regularisation; "
                 "dotted lines = detected onset)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig("results/task2_size_comparison.png", dpi=250, bbox_inches="tight")
    plt.close()
    print("\nSaved results/task2_size_baseline.json and results/task2_size_comparison.png")


if __name__ == "__main__":
    main()