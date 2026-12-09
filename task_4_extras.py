"""
Task 4 extras: fair cost comparison of MLP, CNN and Hybrid, WITHOUT retraining.

Loads the saved models (Task 1 MLP, Task 3 augmented CNN, Task 4 hybrid) and measures,
under identical conditions in one process:
  - test accuracy (sanity check against the report)
  - forward FLOPs per image
  - training memory at batch 128 (weights + grads + Adam + saved activations)
  - compute-only time per training step (alternating rounds, no data loading)
  - number of DENORMAL (subnormal) weights in each saved model, and the training-step
    time with denormals kept vs flushed to zero. Weight decay can shrink weights of
    inactive units below ~1e-38; CPUs process such numbers very slowly, which is what
    made the hybrid's recorded epochs slow despite needing half the FLOPs of the CNN.
  - data-loading cost per epoch WITH vs WITHOUT augmentation (num_workers=0).

Needs task_1_extras.py in the same folder (reuses its measuring functions).

Run from the project root:
    python task_4_extras.py
Outputs:
    results/task4_extras.json
    results/task4_comparison_v2.png
"""

import copy
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import set_seed, get_device, get_cifar10, CIFAR_MLP, CIFAR_CNN, model_stats
from task_1_extras import count_flops, training_memory, time_train_steps
from task_4_hybrid import HybridCNN_MLP, MEAN, STD

LOADER_SAMPLE = 10_000     # images used to time data loading; extrapolated to 50k


def load_models(device):
    mlp = CIFAR_MLP(hidden_dims=(512, 256))
    mlp.load_state_dict(torch.load("models/task1_best_mlp.pt", map_location=device))
    cnn = CIFAR_CNN(base_channels=64, kernel_size=3, fc_dim=256)
    cnn.load_state_dict(torch.load("models/task3_aug_natural.pt", map_location=device))
    hyb = HybridCNN_MLP(base_channels=48, p_drop=0.3)
    hyb.load_state_dict(torch.load("models/task4_hybrid_cnn_mlp.pt", map_location=device))
    return {"MLP (Task 1)": mlp.to(device).eval(),
            "CNN (Task 3, aug)": cnn.to(device).eval(),
            "Hybrid (Task 4)": hyb.to(device).eval()}


def test_accuracy(models, test_set, device):
    loader = DataLoader(test_set, batch_size=500, shuffle=False, num_workers=0)
    out = {}
    with torch.no_grad():
        for name, m in models.items():
            correct = sum((m(x.to(device)).argmax(1) == y.to(device)).sum().item() for x, y in loader)
            out[name] = correct / len(test_set)
    return out


def count_denormals(model):
    tiny = torch.finfo(torch.float32).tiny          # smallest normal float32 (~1.18e-38)
    n_den, n_tot = 0, 0
    for p in model.parameters():
        a = p.detach().abs()
        n_den += ((a > 0) & (a < tiny)).sum().item()
        n_tot += p.numel()
    return {"denormal_weights": int(n_den), "total_weights": int(n_tot),
            "pct": 100 * n_den / n_tot}


def zero_denormals(model):
    """Copy of the model with denormal weights set to 0 (what flush-to-zero does)."""
    m = copy.deepcopy(model)
    tiny = torch.finfo(torch.float32).tiny
    with torch.no_grad():
        for p in m.parameters():
            p[p.abs() < tiny] = 0.0
    return m


def time_data_loading(n=LOADER_SAMPLE, batch=128):
    """Seconds to iterate n training images (num_workers=0, as in the training scripts),
    extrapolated to a 50k-image epoch."""
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    task4_aug = transforms.Compose([      # identical to task_4_hybrid.py
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    task3_aug = transforms.Compose([      # identical to task_3_augmentation.py ('natural')
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    out = {}
    for name, tf in [("no augmentation (Task 1)", plain),
                     ("Task 4 augmentation", task4_aug),
                     ("Task 3 natural augmentation", task3_aug)]:
        ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=tf)
        n_use = min(n, len(ds))
        loader = DataLoader(Subset(ds, range(n_use)), batch_size=batch, shuffle=True, num_workers=0)
        t0 = time.perf_counter()
        for _ in loader:
            pass
        dt = time.perf_counter() - t0
        out[name] = {"s_per_50k_epoch": dt * 50_000 / n_use}
        print(f"  {name:30s}: {out[name]['s_per_50k_epoch']:.1f} s per 50k-image epoch (data only)")
    return out


def main():
    set_seed(42)
    device = get_device()
    print(f"PyTorch {torch.__version__} | CPU threads: {torch.get_num_threads()}")
    models = load_models(device)
    _, test_set = get_cifar10()

    acc = test_accuracy(models, test_set, device)
    print("\nSaved-model test accuracy (should be 0.5389 / 0.7834 / 0.7868):")
    for n, a in acc.items():
        print(f"  {n}: {a:.4f}")

    params = {n: model_stats(m)[0] for n, m in models.items()}
    static_mb = {n: model_stats(m)[1] for n, m in models.items()}

    print("\n[1] Forward FLOPs per image")
    flops = {n: count_flops(m, device) for n, m in models.items()}
    for n, f in flops.items():
        print(f"  {n}: {f / 1e6:.1f} MFLOPs")

    print("\n[2] Training memory at batch 128")
    mem = {n: training_memory(m, device) for n, m in models.items()}
    for n, d in mem.items():
        print(f"  {n}: activations {d['activations_saved_for_backward_mb']:.2f} MB | "
              f"total {d['total_training_state_mb']:.2f} MB")

    print("\n[3] Denormal weights in the saved models")
    denorm = {n: count_denormals(m) for n, m in models.items()}
    for n, d in denorm.items():
        print(f"  {n}: {d['denormal_weights']:,} of {d['total_weights']:,} weights ({d['pct']:.2f}%)")

    print("\n[4] Compute-only training step (alternating rounds, no data loading)")
    torch.set_flush_denormal(False)
    timing = time_train_steps(models, device)
    flush_ok = torch.set_flush_denormal(True)      # returns False if the CPU does not support it
    timing_flush = (time_train_steps({n: zero_denormals(m) for n, m in models.items()}, device)
                    if flush_ok else None)
    torch.set_flush_denormal(False)
    for n in models:
        line = f"  {n}: {timing[n]['median_ms_per_batch']:.1f} ms/batch as saved"
        if timing_flush:
            line += f" | {timing_flush[n]['median_ms_per_batch']:.1f} ms/batch with denormals flushed"
        print(line)

    print("\n[5] Data-loading cost per epoch (num_workers=0, as in training)")
    loading = time_data_loading()

    out = {"device": str(device), "torch_version": torch.__version__,
           "cpu_threads": torch.get_num_threads(), "test_acc": acc, "params": params,
           "static_weight_mb": static_mb, "forward_flops_per_image": flops,
           "training_memory_batch128": mem, "denormal_weights": denorm,
           "compute_only_timing_batch128": timing,
           "compute_only_timing_batch128_flush_denormal": timing_flush,
           "data_loading": loading}
    with open("results/task4_extras.json", "w") as f:
        json.dump(out, f, indent=2)

    # ---- comparison figure: accuracy, params, FLOPs, compute-only time ----
    names = list(models)
    labels = [n.replace(" (", "\n(") for n in names]
    colors = ["#d19a66", "#1f77b4", "#2ca02c"]
    panels = [
        ("10k test accuracy (%)", [acc[n] * 100 for n in names], "{:.2f}%"),
        ("Trainable parameters (M)", [params[n] / 1e6 for n in names], "{:.2f}M"),
        ("Forward MFLOPs per image", [flops[n] / 1e6 for n in names], "{:.1f}"),
    ]
    t_key = timing_flush if timing_flush else timing
    panels.append(("Compute-only ms per batch of 128" + ("\n(denormals flushed)" if timing_flush else ""),
                   [t_key[n]["median_ms_per_batch"] for n in names], "{:.0f}"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, (title, vals, fmt) in zip(axes, panels):
        bars = ax.bar(labels, vals, color=colors, width=0.55)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, fmt.format(v),
                    ha="center", fontsize=9, fontweight="bold")
    plt.suptitle("MLP vs. CNN vs. Hybrid: accuracy and cost measured under identical conditions "
                 "(single seed; timing on one machine, same process)", fontsize=11)
    plt.tight_layout()
    plt.savefig("results/task4_comparison_v2.png", dpi=250, bbox_inches="tight")
    plt.close()
    print("\nSaved results/task4_extras.json and results/task4_comparison_v2.png")


if __name__ == "__main__":
    main()