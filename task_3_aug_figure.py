"""
Task 3 fix: regenerate the augmentation figure with the EXACT transforms used in training
(task_3_augmentation.py, get_aug_loaders). No training, takes a few seconds.

Each row is one transform; column 0 is the original image and the other columns are
independent random draws, because every augmentation is random.

Run from the project root:
    python task_3_aug_figure.py
Output:
    results/task3_augmentation_examples_v2.png   (the old figure is left untouched)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from commons import set_seed

SEED = 42
IMG_INDEX = 7          # same horse image as the original figure
N_DRAWS = 5
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Same parameters as get_aug_loaders() in task_3_augmentation.py
ROWS = [
    ("RandomCrop(32, padding=4)", transforms.RandomCrop(32, padding=4)),
    ("RandomRotation(15)  [±15°]", transforms.RandomRotation(15)),
    ("RandomResizedCrop(32,\nscale=(0.8, 1.0))", transforms.RandomResizedCrop(32, scale=(0.8, 1.0))),
    ("RandomHorizontalFlip(p=0.5)", transforms.RandomHorizontalFlip()),
    ("RandomVerticalFlip(p=0.5)\n[only in 'all' policy]", transforms.RandomVerticalFlip()),
    ("Full 'natural' pipeline\n(as trained)", transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
    ])),
]


def main():
    set_seed(SEED)
    raw = datasets.CIFAR10(root="./data", train=True, download=True)   # PIL images, no normalisation
    img, label = raw[IMG_INDEX]

    fig, axes = plt.subplots(len(ROWS), N_DRAWS + 1, figsize=(1.9 * (N_DRAWS + 1) + 1.6, 1.9 * len(ROWS)))
    for r, (name, tf) in enumerate(ROWS):
        axes[r, 0].imshow(img)
        for c in range(1, N_DRAWS + 1):
            axes[r, c].imshow(tf(img))
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9, labelpad=8)
    axes[0, 0].set_title("Original", fontsize=10, fontweight="bold")
    for c in range(1, N_DRAWS + 1):
        axes[0, c].set_title(f"Random draw {c}", fontsize=10)

    plt.suptitle(f"Training augmentations with the exact parameters used (class: {CLASSES[label]}); "
                 f"black = zero padding / fill", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/task3_augmentation_examples_v2.png", dpi=250, bbox_inches="tight")
    plt.close()
    print("Saved results/task3_augmentation_examples_v2.png")


if __name__ == "__main__":
    main()
