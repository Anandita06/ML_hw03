import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import (
    set_seed, get_device, get_cifar10,
    CIFAR_MLP, CIFAR_CNN, model_stats, train_model, run_epoch
)

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

set_seed(42)
device = get_device()
train_set, test_set = get_cifar10()

# Hyperparameter grids for Appendix comparison
mlp_grid = [
    {"arch": {"hidden_dims": (256, 128)}, "lr": 1e-3, "batch_size": 128},
    {"arch": {"hidden_dims": (512, 256)}, "lr": 1e-3, "batch_size": 128},
    {"arch": {"hidden_dims": (512, 256)}, "lr": 3e-4, "batch_size": 128},
    {"arch": {"hidden_dims": (1024, 512, 256)}, "lr": 1e-3, "batch_size": 128},
]

cnn_grid = [
    {"arch": {"base_channels": 16, "kernel_size": 3, "fc_dim": 128}, "lr": 1e-3, "batch_size": 128},
    {"arch": {"base_channels": 32, "kernel_size": 3, "fc_dim": 256}, "lr": 1e-3, "batch_size": 128},
    {"arch": {"base_channels": 32, "kernel_size": 5, "fc_dim": 256}, "lr": 1e-3, "batch_size": 128},
    {"arch": {"base_channels": 64, "kernel_size": 3, "fc_dim": 256}, "lr": 5e-4, "batch_size": 128},
]

def run_kfold_grid(model_cls, grid, name, k_folds=3, epochs=8):
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    records = []

    print(f"\n=== {name}: {k_folds}-Fold Cross-Validation & Hyperparameter Search ===")
    for cfg in grid:
        fold_val_accs, fold_times = [], []
        for fold, (tr_idx, va_idx) in enumerate(kf.split(train_set)):
            tr_loader = DataLoader(Subset(train_set, tr_idx), batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
            va_loader = DataLoader(Subset(train_set, va_idx), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

            model = model_cls(**cfg["arch"])
            hist = train_model(model, tr_loader, va_loader, device, epochs=epochs, lr=cfg["lr"], verbose=False)
            fold_val_accs.append(hist["val_acc"][-1])
            fold_times.append(hist["avg_epoch_time_s"])

        num_params, static_mb = model_stats(model)
        rec = {
            "model": name,
            "arch": cfg["arch"],
            "lr": cfg["lr"],
            "cv_val_acc_mean": float(np.mean(fold_val_accs)),
            "cv_val_acc_std": float(np.std(fold_val_accs)),
            "avg_epoch_time_s": float(np.mean(fold_times)),
            "num_params": num_params,
            "static_mem_mb": round(static_mb, 3),
        }
        records.append(rec)
        print(f"{rec['arch']} | lr={rec['lr']} -> CV Acc: {rec['cv_val_acc_mean']:.4f} ± {rec['cv_val_acc_std']:.4f} | "
              f"Params: {num_params:,} | Static Mem: {static_mb:.2f}MB | Time/ep: {rec['avg_epoch_time_s']:.1f}s")
    return records

def save_task1_figures(mlp_model, cnn_model, mlp_hist, cnn_hist):
    # Figure 1: First-layer weights (Interpretability)
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.2))
    mlp_w = mlp_model.net[1].weight.detach().cpu().numpy()
    for i in range(8):
        w = mlp_w[i].reshape(3, 32, 32).transpose(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        axes[0, i].imshow(w)
        axes[0, i].axis("off")
        axes[0, i].set_title(f"MLP Unit {i}", fontsize=9)

    cnn_w = cnn_model.features[0].weight.detach().cpu().numpy()
    for i in range(8):
        w = cnn_w[i].transpose(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        axes[1, i].imshow(w)
        axes[1, i].axis("off")
        axes[1, i].set_title(f"CNN Filter {i}", fontsize=9)

    plt.suptitle("First-Layer Weight Visualizations: MLP Global Templates vs. CNN Local Kernels", fontsize=11)
    plt.tight_layout()
    plt.savefig("results/task1_weights.png", dpi=300)
    plt.close()

    # Figure 2: Learning curves (Loss & Accuracy comparison)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs_range = range(1, len(mlp_hist["train_loss"]) + 1)

    ax1.plot(epochs_range, mlp_hist["train_loss"], "--", label="MLP Train Loss")
    ax1.plot(epochs_range, mlp_hist["val_loss"], "-", label="MLP Test/Val Loss")
    ax1.plot(epochs_range, cnn_hist["train_loss"], "--", label="CNN Train Loss")
    ax1.plot(epochs_range, cnn_hist["val_loss"], "-", label="CNN Test/Val Loss")
    ax1.set_title("Cross-Entropy Loss vs. Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs_range, mlp_hist["train_acc"], "--", label="MLP Train Acc")
    ax2.plot(epochs_range, mlp_hist["val_acc"], "-", label="MLP Test/Val Acc")
    ax2.plot(epochs_range, cnn_hist["train_acc"], "--", label="CNN Train Acc")
    ax2.plot(epochs_range, cnn_hist["val_acc"], "-", label="CNN Test/Val Acc")
    ax2.set_title("Accuracy vs. Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results/task1_learning_curves.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    # 1. Run CV Grid Search
    mlp_cv = run_kfold_grid(CIFAR_MLP, mlp_grid, "MLP", k_folds=3, epochs=8)
    cnn_cv = run_kfold_grid(CIFAR_CNN, cnn_grid, "CNN", k_folds=3, epochs=8)

    with open("results/task1_cv_appendix.json", "w") as f:
        json.dump({"mlp": mlp_cv, "cnn": cnn_cv}, f, indent=2)

    # Pick top CV configs automatically
    best_mlp_cfg = max(mlp_cv, key=lambda x: x["cv_val_acc_mean"])
    best_cnn_cfg = max(cnn_cv, key=lambda x: x["cv_val_acc_mean"])

    # 2. Train Winning Models on Full 50k Train Set & Evaluate on 10k Test Set
    full_train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=0)

    print(f"\n=== Training Final Best MLP: {best_mlp_cfg['arch']} (lr={best_mlp_cfg['lr']}) ===")
    best_mlp = CIFAR_MLP(**best_mlp_cfg["arch"])
    mlp_hist = train_model(best_mlp, full_train_loader, test_loader, device, epochs=12, lr=best_mlp_cfg["lr"])
    _, mlp_test_acc = run_epoch(best_mlp, test_loader, nn.CrossEntropyLoss(), device)
    torch.save(best_mlp.state_dict(), "models/task1_best_mlp.pt")

    print(f"\n=== Training Final Best CNN: {best_cnn_cfg['arch']} (lr={best_cnn_cfg['lr']}) ===")
    best_cnn = CIFAR_CNN(**best_cnn_cfg["arch"])
    cnn_hist = train_model(best_cnn, full_train_loader, test_loader, device, epochs=12, lr=best_cnn_cfg["lr"])
    _, cnn_test_acc = run_epoch(best_cnn, test_loader, nn.CrossEntropyLoss(), device)
    torch.save(best_cnn.state_dict(), "models/task1_best_cnn.pt")

    print(f"\nFinal 10k Test Accuracy -> MLP: {mlp_test_acc:.4f} | CNN: {cnn_test_acc:.4f}")

    with open("results/task1_final_comparison.json", "w") as f:
        json.dump({
            "best_mlp_cfg": best_mlp_cfg, "mlp_test_acc": mlp_test_acc, "mlp_hist": mlp_hist,
            "best_cnn_cfg": best_cnn_cfg, "cnn_test_acc": cnn_test_acc, "cnn_hist": cnn_hist
        }, f, indent=2)

    save_task1_figures(best_mlp, best_cnn, mlp_hist, cnn_hist)
    print("Saved plots to results/task1_weights.png and results/task1_learning_curves.png")