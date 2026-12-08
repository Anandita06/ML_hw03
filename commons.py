import time
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    return device

def get_cifar10(data_dir="./data"):
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    return train_set, test_set

class CIFAR_MLP(nn.Module):
    def __init__(self, hidden_dims=(512, 256), p_drop=0.0):
        super().__init__()
        layers = [nn.Flatten()]
        in_dim = 3 * 32 * 32
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            if p_drop > 0:
                layers.append(nn.Dropout(p_drop))
            in_dim = h
        layers.append(nn.Linear(in_dim, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class CIFAR_CNN(nn.Module):
    def __init__(self, base_channels=32, kernel_size=3, fc_dim=256, p_drop=0.0):
        super().__init__()
        pad = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8 -> 4
        )
        fc_layers = [
            nn.Flatten(),
            nn.Linear((base_channels * 4) * 4 * 4, fc_dim),
            nn.ReLU()
        ]
        if p_drop > 0:
            fc_layers.append(nn.Dropout(p_drop))
        fc_layers.append(nn.Linear(fc_dim, 10))
        self.classifier = nn.Sequential(*fc_layers)

    def forward(self, x):
        return self.classifier(self.features(x))

def model_stats(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    static_mem_mb = (param_bytes + buffer_bytes) / (1024 ** 2)
    return num_params, static_mem_mb

def run_epoch(model, loader, loss_fn, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            tot_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
    return tot_loss / n, correct / n

def train_model(model, train_loader, val_loader, device, epochs=10, lr=1e-3, weight_decay=0.0, verbose=True):
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_times": []}

    for ep in range(epochs):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, loss_fn, device, optimizer)
        vl, va = run_epoch(model, val_loader, loss_fn, device)
        dt = time.time() - t0

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)
        history["epoch_times"].append(dt)

        if verbose:
            print(f"Epoch {ep+1:2d}/{epochs} | Train: {tl:.3f} ({ta:.3f}) | Val: {vl:.3f} ({va:.3f}) | {dt:.1f}s")

    history["avg_epoch_time_s"] = float(np.mean(history["epoch_times"]))
    return history