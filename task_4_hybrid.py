import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from commons import set_seed, get_device, CIFAR_MLP, CIFAR_CNN, model_stats, train_model, run_epoch

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

set_seed(42)
device = get_device()

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

# 1. Dual-Branch Hybrid CNN + MLP Architecture
class HybridCNN_MLP(nn.Module):
    """
    Two-Branch Fusion Architecture:
      - Branch A (Local Spatial CNN): Extracts hierarchical 3x3 local features -> 128-d embedding.
      - Branch B (Global Layout MLP): Downsamples 32x32 -> 16x16 via AvgPool2d(2) to preserve
        coarse global spatial/color layout (768-d) -> 128-d embedding.
      - Fusion Classifier: Concatenates [z_cnn (128) || z_mlp (128)] = 256-d -> 128 -> 10 logits.
    """
    def __init__(self, base_channels=48, p_drop=0.3):
        super().__init__()
        # Branch A: Convolutional Spatial Feature Extractor
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(base_channels * 2, base_channels * 3, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8 -> 4
            nn.Flatten(),
            nn.Linear((base_channels * 3) * 4 * 4, 128),
            nn.ReLU(),
        )

        # Branch B: Coarse Global-Context MLP Branch (16x16x3 = 768 inputs)
        self.mlp_branch = nn.Sequential(
            nn.AvgPool2d(kernel_size=2),  # 32x32 -> 16x16 coarse spatial summary
            nn.Flatten(),
            nn.Linear(3 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Fusion Head
        self.fusion_head = nn.Sequential(
            nn.Dropout(p_drop),
            nn.Linear(128 + 128, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        z_cnn = self.cnn_branch(x)
        z_mlp = self.mlp_branch(x)
        z_fused = torch.cat([z_cnn, z_mlp], dim=1)
        return self.fusion_head(z_fused)

# 2. Architectural Diagram Generator for Report
def draw_architecture_diagram(out_path="results/task4_architecture_diagram.png"):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def add_box(x, y, w, h, text, color="#e8f1fa", edge="#2b5c8f"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12",
            facecolor=color, edgecolor=edge, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, fontweight="bold")

    # Input
    add_box(0.3, 2.3, 1.6, 1.4, "Input Image\nCIFAR-10\n(3 × 32 × 32)", color="#f4f4f4", edge="#444444")

    # CNN Branch (Top)
    add_box(2.6, 3.8, 2.5, 1.3, "CNN Branch (Local)\n3×[Conv3×3 + ReLU + Pool]\n48 → 96 → 144 ch", color="#dcebf7", edge="#1f77b4")
    add_box(5.7, 3.8, 1.8, 1.3, "CNN Projection\nLinear(2304→128)\n+ ReLU", color="#dcebf7", edge="#1f77b4")

    # MLP Branch (Bottom)
    add_box(2.6, 0.9, 2.5, 1.3, "MLP Branch (Global)\nAvgPool(2) → Flatten (768)\nLinear(768→256) + ReLU", color="#fde8e8", edge="#d62728")
    add_box(5.7, 0.9, 1.8, 1.3, "MLP Projection\nDropout(0.3)\nLinear(256→128)+ReLU", color="#fde8e8", edge="#d62728")

    # Fusion & Output
    add_box(8.1, 2.1, 1.7, 1.8, "Feature Fusion\nConcat [z_cnn || z_mlp]\n(256-dim vector)", color="#e6f5ea", edge="#2ca02c")
    add_box(10.3, 2.2, 1.4, 1.6, "Classifier Head\nFC(256→128→10)\nClass Logits", color="#fff4db", edge="#d19a66")

    # Arrows
    arrow_kw = dict(arrowstyle="->", lw=1.6, color="#333333")
    ax.annotate("", xy=(2.5, 4.45), xytext=(2.0, 3.2), arrowprops=arrow_kw)
    ax.annotate("", xy=(2.5, 1.55), xytext=(2.0, 2.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.6, 4.45), xytext=(5.2, 4.45), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.6, 1.55), xytext=(5.2, 1.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.0, 3.3), xytext=(7.6, 4.45), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.0, 2.7), xytext=(7.6, 1.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.2, 3.0), xytext=(9.9, 3.0), arrowprops=arrow_kw)

    ax.set_title("Task 4 Hybrid Architecture: Dual-Branch Local-CNN + Global-Context-MLP Fusion", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved architecture diagram to {out_path}")

def plot_model_comparison_bar(summary_list, out_path="results/task4_comparison.png"):
    names = [s["name"] for s in summary_list]
    accs = [s["test_acc"] * 100 for s in summary_list]
    params_m = [s["params"] / 1e6 for s in summary_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = ["#d19a66", "#1f77b4", "#2ca02c"]

    bars1 = ax1.bar(names, accs, color=colors, width=0.52)
    ax1.set_ylabel("10k Test Accuracy (%)")
    ax1.set_title("Test Accuracy Comparison (CIFAR-10)")
    ax1.set_ylim(0, 92)
    ax1.grid(axis="y", alpha=0.3)
    for b, val in zip(bars1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.2f}%", ha="center", fontweight="bold", fontsize=9.5)

    bars2 = ax2.bar(names, params_m, color=colors, width=0.52)
    ax2.set_ylabel("Trainable Parameters (Millions)")
    ax2.set_title("Model Parameter Count Comparison")
    ax2.set_ylim(0, max(params_m) * 1.25)
    ax2.grid(axis="y", alpha=0.3)
    for b, val in zip(bars2, params_m):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.04, f"{val:.2f}M", ha="center", fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved comparison chart to {out_path}")

if __name__ == "__main__":
    draw_architecture_diagram()

    # Use natural augmentations + standard normalized test set for fair comparison
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=0)

    # Train Hybrid CNN + MLP model (15 epochs)
    hybrid = HybridCNN_MLP(base_channels=48, p_drop=0.3)
    h_params, h_mem = model_stats(hybrid)
    print(f"\n=== Training Hybrid CNN+MLP | Params: {h_params:,} ({h_mem:.2f} MB) ===")
    hybrid_hist = train_model(hybrid, train_loader, test_loader, device, epochs=15, lr=7e-4, weight_decay=1e-4)
    _, hybrid_test_acc = run_epoch(hybrid, test_loader, nn.CrossEntropyLoss(), device)
    torch.save(hybrid.state_dict(), "models/task4_hybrid_cnn_mlp.pt")
    print(f"-> Hybrid CNN+MLP 10k Test Acc: {hybrid_test_acc:.4f}")

    # Load Task 1 MLP and CNN metrics for direct 3-way comparison
    mlp_params, _ = model_stats(CIFAR_MLP(hidden_dims=(512, 256)))
    cnn_params, _ = model_stats(CIFAR_CNN(base_channels=64, kernel_size=3, fc_dim=256))

    mlp_acc = 0.5389
    cnn_acc = 0.7834  # Task 3 natural-aug CNN (or 0.7683 unaugmented)
    if os.path.exists("results/task1_final_comparison.json"):
        with open("results/task1_final_comparison.json") as f:
            t1 = json.load(f)
            mlp_acc = t1["mlp_test_acc"]

    comparison = [
        {"name": "Standalone MLP\n(Task 1)", "params": mlp_params, "test_acc": mlp_acc, "avg_epoch_time_s": 7.6},
        {"name": "Standalone CNN\n(Task 1/3)", "params": cnn_params, "test_acc": cnn_acc, "avg_epoch_time_s": 65.8},
        {"name": "Hybrid CNN+MLP\n(Task 4)", "params": h_params, "test_acc": hybrid_test_acc, "avg_epoch_time_s": hybrid_hist["avg_epoch_time_s"]},
    ]

    with open("results/task4_hybrid_results.json", "w") as f:
        json.dump({"comparison": comparison, "hybrid_hist": hybrid_hist}, f, indent=2)

    plot_model_comparison_bar(comparison)
    print("\nSaved results/task4_hybrid_results.json and results/task4_comparison.png")