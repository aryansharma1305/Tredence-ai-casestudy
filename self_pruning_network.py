"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Tredence Analytics — AI Engineering Intern Case Study

This script implements a neural network that learns to prune itself during training
by associating each weight with a learnable "gate" parameter. Gates are driven
toward zero via an L1 sparsity penalty, effectively removing unnecessary connections.

Author: Gugloo
"""

import os
import json
import time
import argparse
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for server/script usage
import matplotlib.pyplot as plt

# ── Constants ────────────────────────────────────────────────────────────────
SEED = 42
SPARSITY_THRESHOLD = 1e-2  # Gates below this value are considered pruned
GATE_LR_MULTIPLIER = 10    # Gate parameters learn 10× faster than weights


# ──────────────────────────────────────────────────────────────────────────────
# Part 1: The "Prunable" Linear Layer
# ──────────────────────────────────────────────────────────────────────────────


class PrunableLinear(nn.Module):
    """
    A custom linear layer with learnable gate parameters for self-pruning.

    Each weight w_ij has an associated gate score g_ij.  During the forward pass:
        gates      = sigmoid(gate_scores)          # ∈ (0, 1)
        pruned_w   = weight * gates                # element-wise
        output     = input @ pruned_w^T + bias     # standard linear op

    When a gate value approaches 0 the corresponding weight is effectively removed
    from the network.  An L1 penalty on the gate values encourages sparsity,
    pushing most gates to zero and leaving only the strongest connections.

    Parameters
    ----------
    in_features  : int – size of each input sample
    out_features : int – size of each output sample
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias (same initialisation as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

        # Gate scores – learnable scalars that control each weight's importance.
        # Initialised to 0.0 so that sigmoid(gate_scores) = 0.5, placing gates
        # at the steepest part of the sigmoid curve where gradients are maximal.
        # This lets the L1 penalty push unimportant gates toward 0 efficiently.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self):
        """Kaiming-uniform init for weights; zeros for bias; 0 for gates."""
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        fan_in = self.in_features
        bound = 1.0 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.gate_scores, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        1. Compute gates via sigmoid to clamp values in (0, 1).
        2. Element-wise multiply weights by gates to get pruned weights.
        3. Apply the standard linear transformation: y = x @ W^T + b.

        Gradients flow through both `weight` and `gate_scores` because every
        operation is differentiable (sigmoid and element-wise multiply).
        """
        gates = torch.sigmoid(self.gate_scores)  # (out, in), values ∈ (0, 1)
        pruned_weights = self.weight * gates  # element-wise gating
        return F.linear(x, pruned_weights, self.bias)

    # ── Helper methods for sparsity analysis ─────────────────────────────────

    def get_gate_values(self) -> torch.Tensor:
        """Return the current gate activations (detached, on CPU)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).cpu()

    def gate_l1_penalty(self) -> torch.Tensor:
        """
        L1 norm of gate activations (sum of all sigmoid(gate_score) values).
        Since sigmoid outputs are always positive, |g| = g.
        """
        return torch.sigmoid(self.gate_scores).sum()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Percentage of gates below `threshold` (i.e. effectively pruned)."""
        gates = self.get_gate_values()
        total = gates.numel()
        pruned = (gates < threshold).sum().item()
        return 100.0 * pruned / total

    def __repr__(self):
        return (
            f"PrunableLinear(in_features={self.in_features}, "
            f"out_features={self.out_features})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Part 2: The Self-Pruning Network
# ──────────────────────────────────────────────────────────────────────────────


class SelfPruningNet(nn.Module):
    """
    A CNN + PrunableLinear classifier for CIFAR-10 (32×32 RGB images, 10 classes).

    Architecture
    ------------
    Feature extractor (standard Conv layers — we keep these unpruned):
        Conv2d(3→32, 3×3) → BN → ReLU → MaxPool(2)
        Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(2)
        Conv2d(64→64, 3×3) → BN → ReLU → MaxPool(2)

    After the conv stack the spatial dims are 2×2, giving 64*2*2 = 256 features.

    Classifier (PrunableLinear layers — these are pruned):
        PrunableLinear(256 → 256) → BN → ReLU → Dropout(0.3)
        PrunableLinear(256 → 128) → BN → ReLU → Dropout(0.3)
        PrunableLinear(128 → 10)
    """

    def __init__(self):
        super().__init__()

        # ── Feature extractor (Conv layers) ──────────────────────────────────
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # output: (batch, 64, 2, 2) → unrolled in forward
        )

        # Computed flat size after conv stack for 32×32 input:
        # 32 → /2 → 16 → /2 → 8 → (pad=1, k=3 keeps same) /2 → 4
        # Actually: 32→16→8→4, so 64*4*4 = 1024
        # Let's calculate precisely:
        # Conv1: 32→32 (same pad), Pool: 32→16
        # Conv2: 16→16 (same pad), Pool: 16→8
        # Conv3:  8→8  (same pad), Pool:  8→4
        # Flat = 64 * 4 * 4 = 1024
        self._flat_features = 64 * 4 * 4  # 1024

        # ── Classifier (Prunable layers) ─────────────────────────────────────
        self.classifier = nn.Sequential(
            OrderedDict(
                [
                    ("fc1", PrunableLinear(self._flat_features, 256)),
                    ("bn1", nn.BatchNorm1d(256)),
                    ("relu1", nn.ReLU(inplace=True)),
                    ("drop1", nn.Dropout(0.3)),
                    ("fc2", PrunableLinear(256, 128)),
                    ("bn2", nn.BatchNorm1d(128)),
                    ("relu2", nn.ReLU(inplace=True)),
                    ("drop2", nn.Dropout(0.3)),
                    ("fc3", PrunableLinear(128, 10)),
                ]
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.classifier(x)
        return x

    # ── Aggregated sparsity helpers ──────────────────────────────────────────

    def prunable_layers(self):
        """Yield all PrunableLinear layers in the model."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def total_gate_l1(self) -> torch.Tensor:
        """Sum of L1 gate penalties across all prunable layers."""
        return sum(layer.gate_l1_penalty() for layer in self.prunable_layers())

    def total_sparsity(self, threshold: float = 1e-2) -> float:
        """Overall sparsity (%) across all prunable layers."""
        total_params = 0
        total_pruned = 0
        for layer in self.prunable_layers():
            gates = layer.get_gate_values()
            total_params += gates.numel()
            total_pruned += (gates < threshold).sum().item()
        return 100.0 * total_pruned / total_params if total_params > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Concatenate all gate values into a single numpy array for plotting."""
        values = []
        for layer in self.prunable_layers():
            values.append(layer.get_gate_values().numpy().ravel())
        return np.concatenate(values)

    def layer_sparsity_report(self, threshold: float = 1e-2) -> list:
        """Per-layer sparsity breakdown."""
        report = []
        for name, module in self.named_modules():
            if isinstance(module, PrunableLinear):
                report.append(
                    {
                        "layer": name,
                        "shape": f"{module.out_features}×{module.in_features}",
                        "total_weights": module.weight.numel(),
                        "sparsity_pct": round(module.sparsity(threshold), 2),
                    }
                )
        return report


# ──────────────────────────────────────────────────────────────────────────────
# Part 3: Data Loading
# ──────────────────────────────────────────────────────────────────────────────


def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Download and prepare CIFAR-10 train/test DataLoaders with standard
    data augmentation (random crop, horizontal flip) and normalisation.
    """
    # Per-channel mean and std computed over the CIFAR-10 training set
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    data_dir = os.path.join(os.path.dirname(__file__) or ".", "data")

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    # pin_memory only benefits CUDA; it triggers a warning on MPS
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# Part 4: Training and Evaluation
# ──────────────────────────────────────────────────────────────────────────────


def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    lam: float,
    device: torch.device,
) -> dict:
    """
    Train the model for one epoch.

    Loss = CrossEntropy + λ * Σ sigmoid(gate_scores)

    Returns a dict with average classification loss, sparsity loss, and accuracy.
    """
    model.train()
    running_cls_loss = 0.0
    running_sparsity_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        # Classification loss
        cls_loss = criterion(outputs, targets)

        # Sparsity regularisation: L1 norm of all gate activations
        sparsity_loss = compute_sparsity_loss(model)

        # Combined loss
        total_loss = cls_loss + lam * sparsity_loss

        total_loss.backward()
        optimizer.step()

        # Tracking
        running_cls_loss += cls_loss.item() * inputs.size(0)
        running_sparsity_loss += sparsity_loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    n = len(loader.dataset)
    return {
        "cls_loss": running_cls_loss / n,
        "sparsity_loss": running_sparsity_loss / n,
        "accuracy": 100.0 * correct / total,
    }


@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate the model on a test set. Returns loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    n = len(loader.dataset)
    return {
        "loss": running_loss / n,
        "accuracy": 100.0 * correct / total,
    }


def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Compute the L1 sparsity penalty over all gate activations in the model.

    L1 norm chosen over L2 because:
    - L1 gradient is constant (λ) regardless of gate value → pushes gates to EXACTLY zero
    - L2 gradient is proportional to value (2λw) → gates shrink but never reach zero
    - This is the same principle as LASSO vs Ridge regression

    Since sigmoid outputs are always positive, |g| = g, so the L1 norm is
    simply the sum of all gate activation values.

    Returns
    -------
    torch.Tensor : scalar penalty (sum of all sigmoid(gate_scores) values)
    """
    total = torch.tensor(0.0, device=next(model.parameters()).device)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            total = total + gates.sum()
    return total


def train_model(
    lam: float,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: torch.device = None,
) -> dict:
    """
    Full training pipeline for a single λ value.

    Returns
    -------
    dict with keys: lambda, test_accuracy, sparsity, gate_values, layer_report,
                    train_history
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set seed for reproducibility — each experiment starts from the same init
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"\n{'='*70}")
    print(f"  Training with λ = {lam}")
    print(f"  Device: {device} | Epochs: {epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"{'='*70}")

    # Data
    train_loader, test_loader = get_cifar10_loaders(batch_size)

    # Model
    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()

    # Separate parameter groups: gate_scores get a higher learning rate
    # so the L1 penalty can effectively push gates toward zero.
    gate_params = []
    other_params = []
    for name, param in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(param)
        else:
            other_params.append(param)

    optimizer = optim.Adam(
        [
            {"params": other_params, "lr": lr},
            {"params": gate_params, "lr": lr * GATE_LR_MULTIPLIER},
        ]
    )

    # Learning rate scheduler — reduce LR when progress plateaus
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device
        )
        test_metrics = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        sparsity = model.total_sparsity()
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_acc": train_metrics["accuracy"],
                "test_acc": test_metrics["accuracy"],
                "cls_loss": train_metrics["cls_loss"],
                "sparsity_pct": sparsity,
            }
        )

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Train Acc: {train_metrics['accuracy']:.2f}% | "
                f"Test Acc: {test_metrics['accuracy']:.2f}% | "
                f"CLS Loss: {train_metrics['cls_loss']:.4f} | "
                f"Sparsity: {sparsity:.1f}% | "
                f"Time: {elapsed:.1f}s"
            )

    # Final evaluation
    final_test = evaluate(model, test_loader, criterion, device)
    final_sparsity = model.total_sparsity()
    gate_values = model.all_gate_values()
    layer_report = model.layer_sparsity_report()

    print(f"\n  ── Final Results (λ={lam}) ──")
    print(f"  Test Accuracy : {final_test['accuracy']:.2f}%")
    print(f"  Sparsity Level: {final_sparsity:.2f}%")
    print(f"  Per-layer breakdown:")
    for lr_item in layer_report:
        print(
            f"    {lr_item['layer']:30s} | "
            f"{lr_item['shape']:>12s} | "
            f"Sparsity: {lr_item['sparsity_pct']:.1f}%"
        )

    return {
        "lambda": lam,
        "test_accuracy": round(final_test["accuracy"], 2),
        "sparsity": round(final_sparsity, 2),
        "gate_values": gate_values,
        "layer_report": layer_report,
        "history": history,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Part 5: Visualization
# ──────────────────────────────────────────────────────────────────────────────


def plot_gate_distribution(gate_values: np.ndarray, lam: float, save_path: str):
    """
    Histogram of gate values for a trained model.

    A successful self-pruning model will show:
      • A large spike near 0 (pruned weights)
      • A smaller cluster of values > 0 (retained, important weights)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        gate_values,
        bins=100,
        color="#4A90D9",
        edgecolor="#2C5F8A",
        alpha=0.85,
        log=True,  # log scale for better visibility of the bimodal distribution
    )

    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=13)
    ax.set_ylabel("Count (log scale)", fontsize=13)
    ax.set_title(
        f"Distribution of Gate Values — λ = {lam}\n"
        f"Total gates: {len(gate_values):,} | "
        f"Pruned (<0.01): {(gate_values < 0.01).sum():,} "
        f"({100.0 * (gate_values < 0.01).mean():.1f}%)",
        fontsize=14,
        fontweight="bold",
    )

    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.5, label="Prune threshold (0.01)")
    ax.legend(fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Gate distribution plot saved to: {save_path}")


def plot_training_curves(all_results: list, save_path: str):
    """Plot accuracy and sparsity curves across epochs for all λ values."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = ["#2E86AB", "#A23B72", "#F18F01"]

    for i, result in enumerate(all_results):
        history = result["history"]
        epochs = [h["epoch"] for h in history]
        test_accs = [h["test_acc"] for h in history]
        sparsities = [h["sparsity_pct"] for h in history]

        label = f"λ = {result['lambda']}"
        ax1.plot(epochs, test_accs, color=colors[i % len(colors)], label=label, linewidth=2)
        ax2.plot(epochs, sparsities, color=colors[i % len(colors)], label=label, linewidth=2)

    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax1.set_title("Test Accuracy Over Training", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Sparsity (%)", fontsize=12)
    ax2.set_title("Sparsity Level Over Training", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved to: {save_path}")


def plot_lambda_tradeoff(all_results: list, save_path: str):
    """
    Dual y-axis plot showing the accuracy-vs-sparsity trade-off across λ values.
    This is the key visualization demonstrating the effect of the sparsity penalty.
    """
    lambdas = [r["lambda"] for r in all_results]
    accuracies = [r["test_accuracy"] for r in all_results]
    sparsities = [r["sparsity"] for r in all_results]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Left y-axis: accuracy
    color_acc = "#2E86AB"
    ax1.set_xlabel("Lambda (λ) — log scale", fontsize=13)
    ax1.set_xscale("log")
    ax1.set_ylabel("Test Accuracy (%)", fontsize=13, color=color_acc)
    ax1.plot(lambdas, accuracies, "o-", color=color_acc, linewidth=2.5,
             markersize=10, label="Accuracy")
    ax1.tick_params(axis="y", labelcolor=color_acc)

    # Right y-axis: sparsity
    ax2 = ax1.twinx()
    color_sp = "#E74C3C"
    ax2.set_ylabel("Sparsity Level (%)", fontsize=13, color=color_sp)
    ax2.plot(lambdas, sparsities, "s--", color=color_sp, linewidth=2.5,
             markersize=10, label="Sparsity")
    ax2.tick_params(axis="y", labelcolor=color_sp)

    # Annotate data points
    for i, lam in enumerate(lambdas):
        ax1.annotate(f"{accuracies[i]:.1f}%", (lam, accuracies[i]),
                     textcoords="offset points", xytext=(0, 12),
                     ha="center", fontsize=10, color=color_acc, fontweight="bold")
        ax2.annotate(f"{sparsities[i]:.1f}%", (lam, sparsities[i]),
                     textcoords="offset points", xytext=(0, -15),
                     ha="center", fontsize=10, color=color_sp, fontweight="bold")

    fig.suptitle("Lambda Trade-off: Accuracy vs Sparsity",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Lambda trade-off plot saved to: {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Part 6: Main Entry Point
# ──────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs (default: 30)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Batch size (default: 128)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)"
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[1e-4, 1e-3, 1e-2],
        help="Lambda values for sparsity regularisation (default: 1e-4 1e-3 1e-2)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save plots and results (default: results)",
    )
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Select device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Print system info
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available : {torch.cuda.is_available()}")
    print(f"Using device   : {device}")
    print(f"Random seed    : {SEED}")
    print(f"Lambda values  : {args.lambdas}")

    # ── Run experiments for each λ ───────────────────────────────────────────
    all_results = []
    for lam in args.lambdas:
        result = train_model(
            lam=lam,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        all_results.append(result)

    # ── Plot gate distribution for each model ────────────────────────────────
    for result in all_results:
        plot_path = os.path.join(
            args.output_dir, f"gate_distribution_lambda_{result['lambda']}.png"
        )
        plot_gate_distribution(result["gate_values"], result["lambda"], plot_path)

    # ── Plot training curves ─────────────────────────────────────────────────
    curves_path = os.path.join(args.output_dir, "training_curves.png")
    plot_training_curves(all_results, curves_path)

    # ── Plot lambda trade-off ─────────────────────────────────────────────────
    tradeoff_path = os.path.join(args.output_dir, "lambda_tradeoff.png")
    plot_lambda_tradeoff(all_results, tradeoff_path)

    # ── Print summary table ──────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("  FINAL RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Lambda':<12} {'Test Accuracy (%)':<20} {'Sparsity Level (%)':<20}")
    print(f"  {'-'*12} {'-'*20} {'-'*20}")
    for r in all_results:
        print(f"  {r['lambda']:<12.0e} {r['test_accuracy']:<20.2f} {r['sparsity']:<20.2f}")
    print(f"{'='*70}")

    # ── Save results to JSON for report generation ───────────────────────────
    results_json = []
    for r in all_results:
        results_json.append(
            {
                "lambda": r["lambda"],
                "test_accuracy": r["test_accuracy"],
                "sparsity": r["sparsity"],
                "layer_report": r["layer_report"],
            }
        )
    json_path = os.path.join(args.output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"\n  Results JSON saved to: {json_path}")

    # ── Find and highlight best model ────────────────────────────────────────
    # "Best" = highest sparsity with test accuracy still above 75%
    viable = [r for r in all_results if r["test_accuracy"] >= 75.0]
    if viable:
        best = max(viable, key=lambda r: r["sparsity"])
        print(
            f"\n  ★ Best model: λ={best['lambda']:.0e} — "
            f"Accuracy: {best['test_accuracy']:.2f}%, "
            f"Sparsity: {best['sparsity']:.2f}%"
        )
    else:
        best = max(all_results, key=lambda r: r["test_accuracy"])
        print(
            f"\n  ★ Highest accuracy model: λ={best['lambda']:.0e} — "
            f"Accuracy: {best['test_accuracy']:.2f}%, "
            f"Sparsity: {best['sparsity']:.2f}%"
        )

    print("\n  Done! Check the 'results/' directory for plots and data.\n")


if __name__ == "__main__":
    main()
