"""
Task 4 (optional) ablation: is the MLP branch actually helping?

Trains each branch of the hybrid ALONE with exactly the hybrid's recipe
(same augmentation, Adam lr=7e-4, weight_decay=1e-4, dropout 0.3 before the head,
15 epochs, seed 42) and compares with the saved hybrid result.

  cnn : CNN branch (48->96->144 ch -> 128-d) + head   -> isolates the narrowed CNN
  mlp : MLP branch (AvgPool -> 768 -> 256 -> 128) + head -> global-layout branch alone

Run from the project root:
    python task_4_ablation.py            # both (CNN-only is the slow one, ~15-30 min on CPU)
    python task_4_ablation.py --which cnn
    python task_4_ablation.py --which mlp
Outputs:
    results/task4_ablation.json
    results/task4_ablation.png
"""

import argparse
import json
import os

import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import set_seed, get_device, model_stats, run_epoch, train_model
from task_4_hybrid import HybridCNN_MLP, MEAN, STD

EPOCHS = 15
LR = 7e-4
WD = 1e-4
P_DROP = 0.3


class SingleBranch(nn.Module):
    """One branch of HybridCNN_MLP + a head of the same form as the hybrid's fusion head
    (Dropout -> Linear(128->128) -> ReLU -> Linear(128->10)); only the input width
    changes from 256 (concatenation) to 128 (one branch)."""
    def __init__(self, which):
        super().__init__()
        ref = HybridCNN_MLP(base_channels=48, p_drop=P_DROP)
        self.branch = ref.cnn_branch if which == "cnn" else ref.mlp_branch
        self.head = nn.Sequential(nn.Dropout(P_DROP), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.branch(x))


def loaders():
    train_tf = transforms.Compose([       # identical to task_4_hybrid.py
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tr = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    te = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
    return (DataLoader(tr, batch_size=128, shuffle=True, num_workers=0),
            DataLoader(te, batch_size=128, shuffle=False, num_workers=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["cnn", "mlp", "both"], default="both")
    args = ap.parse_args()
    which = ["cnn", "mlp"] if args.which == "both" else [args.which]

    device = get_device()
    path = "results/task4_ablation.json"
    results = json.load(open(path)) if os.path.exists(path) else {}

    for w in which:
        set_seed(42)
        train_loader, test_loader = loaders()
        set_seed(42)
        model = SingleBranch(w)
        n_params, mb = model_stats(model)
        name = "CNN branch only" if w == "cnn" else "MLP branch only"
        print(f"\n=== {name} | Params: {n_params:,} ({mb:.2f} MB) ===")
        hist = train_model(model, train_loader, test_loader, device, epochs=EPOCHS, lr=LR, weight_decay=WD)
        _, acc = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
        print(f"-> {name}: test acc {acc:.4f}")
        results[name] = {"params": n_params, "static_mb": mb, "test_acc": acc, "hist": hist}
        with open(path, "w") as f:          # save after each run
            json.dump(results, f, indent=2)

    with open("results/task4_hybrid_results.json") as f:
        hyb = json.load(f)
    rows = {k: (v["test_acc"], v["params"], v["hist"]["val_acc"]) for k, v in results.items()}
    hyb_params = next(c["params"] for c in hyb["comparison"] if "Hybrid" in c["name"])
    rows["Hybrid (both branches)"] = (hyb["hybrid_hist"]["val_acc"][-1], hyb_params, hyb["hybrid_hist"]["val_acc"])

    print("\nModel                    | params    | test acc")
    for k, (a, p, _) in rows.items():
        print(f"{k:25s}| {p:9,d} | {a * 100:.2f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"CNN branch only": "#1f77b4", "MLP branch only": "#d19a66", "Hybrid (both branches)": "#2ca02c"}
    for k, (a, p, curve) in rows.items():
        ax1.plot(np.arange(1, len(curve) + 1), np.array(curve) * 100, "-o", ms=3,
                 color=colors.get(k), label=k)
    ax1.set(title="Test accuracy per epoch (identical recipe)", xlabel="Epoch", ylabel="Accuracy (%)")
    ax1.grid(alpha=0.3); ax1.legend()
    ks = list(rows)
    bars = ax2.bar([k.replace(" (", "\n(") for k in ks], [rows[k][0] * 100 for k in ks],
                   color=[colors.get(k) for k in ks], width=0.55)
    for b, k in zip(bars, ks):
        ax2.text(b.get_x() + b.get_width() / 2, rows[k][0] * 100 + 1,
                 f"{rows[k][0] * 100:.2f}%\n{rows[k][1] / 1e3:.0f}k params", ha="center", fontsize=9)
    ax2.set(title="Final test accuracy", ylabel="Accuracy (%)", ylim=(0, 100))
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/task4_ablation.png", dpi=250, bbox_inches="tight")
    plt.close()
    print("\nSaved results/task4_ablation.json and results/task4_ablation.png")


if __name__ == "__main__":
    main()