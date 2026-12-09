"""
Task 1 extras: measurements added after review, WITHOUT retraining.

Loads the models already saved by task_1_mlp_vs_cnn.py
(models/task1_best_mlp.pt and models/task1_best_cnn.pt), so every number already
in the report (accuracies, CV results, learning curves) stays valid.

It adds:
  1. FLOPs per image (forward pass), counted from the actual layers.
  2. Training memory, MEASURED rather than guessed:
       weights + gradients + Adam moment buffers (m, v) + activations
       that autograd actually stores for the backward pass (batch = 128).
  3. Compute-only training speed (forward + backward + Adam step on a fixed
     batch, no data loading), timed for both models in alternating rounds so
     background load affects both equally.
  4. Sample standard deviation (ddof=1) of the 3-fold CV accuracies.
  5. Better interpretability figures:
       - all 64 CNN first-layer filters + 16 MLP units, zero-centred colour scale
       - CNN first-layer feature maps for one test image
  6. Translation-robustness test: accuracy of both models on test images
     shifted by 0-8 pixels (tests the "translation equivariance" claim).

Run from the project root (same folder as commons.py):
    python task_1_extras.py
Outputs:
    results/task1_extras.json
    results/task1_weights_full.png
    results/task1_feature_maps.png
    results/task1_shift_robustness.png
"""

import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commons import set_seed, get_device, get_cifar10, CIFAR_MLP, CIFAR_CNN, model_stats

BATCH = 128
N_TRAIN = 50_000
MB = 1024 ** 2
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2470, 0.2435, 0.2616])
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_task1_models(device):
    mlp = CIFAR_MLP(hidden_dims=(512, 256))
    cnn = CIFAR_CNN(base_channels=64, kernel_size=3, fc_dim=256)
    mlp.load_state_dict(torch.load("models/task1_best_mlp.pt", map_location=device))
    cnn.load_state_dict(torch.load("models/task1_best_cnn.pt", map_location=device))
    return mlp.to(device).eval(), cnn.to(device).eval()


# ----------------------------------------------------------------------------
# 1. FLOPs
# ----------------------------------------------------------------------------
def count_flops(model, device):
    """Forward FLOPs per image for Conv2d and Linear layers (1 multiply-add = 2 FLOPs).
    ReLU, pooling and bias additions are ignored (they are <1% of the total)."""
    flops = []

    def conv_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        flops.append(2 * out[0].numel() * k)          # out[0] = one image: C*H*W outputs

    def linear_hook(m, inp, out):
        flops.append(2 * m.in_features * m.out_features)

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32, device=device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(sum(flops))


# ----------------------------------------------------------------------------
# 2. Training memory
# ----------------------------------------------------------------------------
def training_memory(model, device, batch=BATCH):
    """Measures the tensors autograd keeps alive for backward (activations),
    and adds weights + gradients + Adam's two moment buffers.
    Excludes allocator overhead and temporary workspaces, so it is a lower bound
    on the true process peak, but every term is measured, not assumed."""
    model = copy.deepcopy(model).to(device).train()
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = {}

    def pack(t):
        s = t.untyped_storage()
        ptr = s.data_ptr()
        if ptr != 0 and ptr not in param_ptrs:   # weights are counted separately
            saved[ptr] = s.nbytes()              # dedupe views of the same storage
        return t

    x = torch.randn(batch, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = F.cross_entropy(model(x), y)
    loss.backward()

    weight_b = sum(p.numel() * p.element_size() for p in model.parameters())
    act_b = sum(saved.values())
    out = {
        "weights_mb": weight_b / MB,
        "gradients_mb": weight_b / MB,
        "adam_moments_mb": 2 * weight_b / MB,
        "activations_saved_for_backward_mb": act_b / MB,
        "total_training_state_mb": (4 * weight_b + act_b) / MB,
    }

    if device.type == "cuda":   # on a GPU we can also read the real allocator peak
        m2 = copy.deepcopy(model)
        opt = torch.optim.Adam(m2.parameters(), lr=1e-3)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m2(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        out["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / MB
    return out


# ----------------------------------------------------------------------------
# 3. Compute-only timing
# ----------------------------------------------------------------------------
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_train_steps(models, device, batch=BATCH, iters=20, warmup=5, rounds=3):
    """Time forward+backward+Adam step on a fixed random batch (no data loading,
    no evaluation pass). Models are timed in alternating rounds; the median
    per-batch time is reported."""
    x = torch.randn(batch, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    setups = {}
    for name, m in models.items():
        mm = copy.deepcopy(m).to(device).train()          # never touch the loaded weights
        setups[name] = (mm, torch.optim.Adam(mm.parameters(), lr=1e-3))
    times = {name: [] for name in models}

    def step(mm, opt):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(mm(x), y).backward()
        opt.step()

    for _ in range(rounds):
        for name, (mm, opt) in setups.items():
            for _ in range(warmup):
                step(mm, opt)
            _sync(device)
            for _ in range(iters):
                t0 = time.perf_counter()
                step(mm, opt)
                _sync(device)
                times[name].append(time.perf_counter() - t0)

    batches_per_epoch = math.ceil(N_TRAIN / batch)
    out = {}
    for name, ts in times.items():
        med = float(np.median(ts))
        out[name] = {
            "median_ms_per_batch": med * 1000,
            "iqr_ms": [float(np.percentile(ts, 25) * 1000), float(np.percentile(ts, 75) * 1000)],
            "compute_only_s_per_epoch": med * batches_per_epoch,
        }
    return out


# ----------------------------------------------------------------------------
# 4. CV sample SD
# ----------------------------------------------------------------------------
def cv_sample_sd(path="results/task1_cv_appendix.json", k=3):
    """The original script used np.std (ddof=0). With k folds the sample SD is
    sd_pop * sqrt(k / (k - 1)), so no retraining is needed."""
    with open(path) as f:
        cv = json.load(f)
    rows = []
    for fam in ("mlp", "cnn"):
        for r in cv[fam]:
            rows.append({
                "model": r["model"], "arch": r["arch"], "lr": r["lr"],
                "cv_mean_pct": 100 * r["cv_val_acc_mean"],
                "cv_sd_pop_pct": 100 * r["cv_val_acc_std"],
                "cv_sd_sample_pct": 100 * r["cv_val_acc_std"] * math.sqrt(k / (k - 1)),
            })
    return rows


# ----------------------------------------------------------------------------
# 5. Interpretability figures
# ----------------------------------------------------------------------------
def _zero_centred(w):
    """Map weights to [0,1] with 0 -> mid-grey, so sign and colour opponency are visible
    (min-max scaling per filter hides this)."""
    m = np.abs(w).max() + 1e-8
    return 0.5 + 0.5 * w / m


def plot_weights_full(mlp, cnn, path="results/task1_weights_full.png"):
    cnn_w = cnn.features[0].weight.detach().cpu().numpy()        # (64, 3, 3, 3)
    mlp_w = mlp.net[1].weight.detach().cpu().numpy()             # (512, 3072)

    fig = plt.figure(figsize=(15, 7.2))
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1])

    ax_c = left.subplots(8, 8)
    for i, ax in enumerate(ax_c.flat):
        ax.imshow(_zero_centred(cnn_w[i].transpose(1, 2, 0)), interpolation="nearest")
        ax.axis("off")
    left.suptitle("CNN: all 64 first-layer 3×3×3 filters\n(zero-centred colour scale: grey = 0)",
                  fontsize=11)

    ax_m = right.subplots(4, 4)
    for i, ax in enumerate(ax_m.flat):
        ax.imshow(_zero_centred(mlp_w[i].reshape(3, 32, 32).transpose(1, 2, 0)),
                  interpolation="nearest")
        ax.set_title(f"Unit {i}", fontsize=8)
        ax.axis("off")
    right.suptitle("MLP: first-layer weights of 16 hidden units\nreshaped to 32×32×3 (same colour scale)",
                   fontsize=11)

    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_feature_maps(cnn, test_set, device, img_idx=None, n_show=8,
                      path="results/task1_feature_maps.png"):
    """Show the most active first-layer filters next to the feature map they produce
    on one test image: shows *where* each local detector fires."""
    if img_idx is None:                                   # first test image of class 'horse'
        img_idx = next(i for i, t in enumerate(test_set.targets) if t == 7)
    x, label = test_set[img_idx]
    with torch.no_grad():
        fmap = F.relu(cnn.features[0](x.unsqueeze(0).to(device)))[0].cpu().numpy()  # (64,32,32)
    order = np.argsort(fmap.reshape(64, -1).std(1))[::-1][:n_show]
    w = cnn.features[0].weight.detach().cpu().numpy()

    img = (x.numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 1)
    fig, axes = plt.subplots(2, n_show + 1, figsize=(2 * (n_show + 1), 4.4))
    axes[0, 0].imshow(img); axes[0, 0].set_title(f"Input ({CLASSES[label]})", fontsize=9)
    axes[1, 0].axis("off")
    for j, f_idx in enumerate(order, start=1):
        axes[0, j].imshow(_zero_centred(w[f_idx].transpose(1, 2, 0)), interpolation="nearest")
        axes[0, j].set_title(f"Filter {f_idx}", fontsize=9)
        axes[1, j].imshow(fmap[f_idx], cmap="magma")
        axes[1, j].set_title("ReLU response", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].axis("off")
    plt.suptitle("CNN first layer: each 3×3 filter is a local detector applied at every position",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return int(img_idx), [int(i) for i in order]


# ----------------------------------------------------------------------------
# 6. Translation robustness
# ----------------------------------------------------------------------------
def shift_images(x, dx, dy):
    """Shift a batch right by dx and down by dy pixels, filling with 0
    (= the training-set mean colour after normalisation). No wrap-around."""
    pad = max(abs(dx), abs(dy))
    if pad == 0:
        return x
    H, W = x.shape[-2:]
    xp = F.pad(x, (pad, pad, pad, pad))
    return xp[..., pad - dy: pad - dy + H, pad - dx: pad - dx + W]


def shift_robustness(models, test_set, device, shifts=(0, 1, 2, 3, 4, 6, 8)):
    loader = DataLoader(test_set, batch_size=500, shuffle=False, num_workers=0)
    xs, ys = zip(*[(x, y) for x, y in loader])
    X, Y = torch.cat(xs).to(device), torch.cat(ys).to(device)
    res = {name: [] for name in models}
    for s in shifts:
        dirs = [(0, 0)] if s == 0 else [(s, 0), (-s, 0), (0, s), (0, -s)]
        for name, m in models.items():
            m.eval()
            accs = []
            with torch.no_grad():
                for dx, dy in dirs:
                    correct = 0
                    for i in range(0, len(X), 500):
                        xb = shift_images(X[i:i + 500], dx, dy)
                        correct += (m(xb).argmax(1) == Y[i:i + 500]).sum().item()
                    accs.append(correct / len(X))
            res[name].append(float(np.mean(accs)))
        print(f"  shift {s} px: " + " | ".join(f"{n} {res[n][-1]:.4f}" for n in models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, accs in res.items():
        ax1.plot(shifts, np.array(accs) * 100, "-o", label=name)
        ax2.plot(shifts, np.array(accs) / accs[0] * 100, "-o", label=name)
    ax1.set(xlabel="Shift (pixels, mean of up/down/left/right)", ylabel="Test accuracy (%)",
            title="Accuracy on shifted test images")
    ax2.set(xlabel="Shift (pixels)", ylabel="% of unshifted accuracy",
            title="Relative accuracy (normalised to 0-px shift)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout()
    plt.savefig("results/task1_shift_robustness.png", dpi=200)
    plt.close()
    return {"shifts_px": list(shifts), "accuracy": res}


# ----------------------------------------------------------------------------
def main():
    set_seed(42)
    device = get_device()
    os.makedirs("results", exist_ok=True)
    print(f"PyTorch {torch.__version__} | CPU threads: {torch.get_num_threads()}")

    mlp, cnn = load_task1_models(device)
    models = {"MLP": mlp, "CNN": cnn}
    _, test_set = get_cifar10()

    # sanity check: saved models reproduce the reported test accuracy
    loader = DataLoader(test_set, batch_size=500, shuffle=False, num_workers=0)
    sanity = {}
    with torch.no_grad():
        for name, m in models.items():
            correct = sum((m(x.to(device)).argmax(1) == y.to(device)).sum().item() for x, y in loader)
            sanity[name] = correct / len(test_set)
    print(f"\nSaved-model test accuracy (should be 0.5389 / 0.7683): "
          f"MLP {sanity['MLP']:.4f} | CNN {sanity['CNN']:.4f}")

    print("\n[1] FLOPs per image (forward)")
    flops = {n: count_flops(m, device) for n, m in models.items()}
    for n, f in flops.items():
        print(f"  {n}: {f / 1e6:.1f} MFLOPs  (training step ≈ 3× forward ≈ {3 * f / 1e6:.0f} MFLOPs/image)")
    print(f"  CNN/MLP ratio: {flops['CNN'] / flops['MLP']:.1f}×")

    print("\n[2] Training memory at batch 128 (measured)")
    mem = {n: training_memory(m, device) for n, m in models.items()}
    for n, d in mem.items():
        print(f"  {n}: weights {d['weights_mb']:.2f} + grads {d['gradients_mb']:.2f} + "
              f"Adam {d['adam_moments_mb']:.2f} + activations {d['activations_saved_for_backward_mb']:.2f} "
              f"= {d['total_training_state_mb']:.2f} MB"
              + (f" | CUDA peak {d['cuda_max_allocated_mb']:.2f} MB" if "cuda_max_allocated_mb" in d else ""))

    print("\n[3] Compute-only training time (fixed batch, no data loading)")
    timing = time_train_steps(models, device)
    for n, d in timing.items():
        print(f"  {n}: {d['median_ms_per_batch']:.1f} ms/batch (IQR {d['iqr_ms'][0]:.1f}-{d['iqr_ms'][1]:.1f}) "
              f"-> {d['compute_only_s_per_epoch']:.1f} s per 50k-image epoch")
    print(f"  CNN/MLP ratio: {timing['CNN']['median_ms_per_batch'] / timing['MLP']['median_ms_per_batch']:.1f}×")

    print("\n[4] CV accuracy with sample SD (ddof=1)")
    cv_rows = cv_sample_sd()
    for r in cv_rows:
        print(f"  {r['model']} {r['arch']} lr={r['lr']}: {r['cv_mean_pct']:.2f}% ± {r['cv_sd_sample_pct']:.2f}% "
              f"(population SD was {r['cv_sd_pop_pct']:.2f}%)")

    print("\n[5] Interpretability figures")
    plot_weights_full(mlp, cnn)
    img_idx, top_filters = plot_feature_maps(cnn, test_set, device)
    print("  saved results/task1_weights_full.png and results/task1_feature_maps.png")

    print("\n[6] Translation robustness")
    shift = shift_robustness(models, test_set, device)
    print("  saved results/task1_shift_robustness.png")

    params = {n: model_stats(m)[0] for n, m in models.items()}
    out = {
        "device": str(device), "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "saved_model_test_acc": sanity,
        "params": params,
        "forward_flops_per_image": flops,
        "training_memory_batch128": mem,
        "compute_only_timing_batch128": timing,
        "cv_with_sample_sd": cv_rows,
        "feature_map_example": {"test_index": img_idx, "filters_shown": top_filters},
        "shift_robustness": shift,
    }
    with open("results/task1_extras.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/task1_extras.json")


if __name__ == "__main__":
    main()