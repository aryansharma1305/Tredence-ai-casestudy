# Self-Pruning Neural Network — CIFAR-10

**Tredence Analytics — AI Engineering Intern Case Study**

A neural network that learns to prune itself during training. Instead of a post-training pruning step, the network has a built-in mechanism to identify and dynamically remove its own weakest connections via learnable gate parameters and L1 sparsity regularization.

## How It Works

1. **PrunableLinear Layer** — Each weight has an associated learnable *gate score*. During the forward pass, `gates = sigmoid(gate_scores)` produces values in (0, 1), and the effective weight becomes `weight * gates`. A gate near 0 effectively removes that connection.

2. **L1 Sparsity Penalty** — The training loss includes a regularization term: `Total Loss = CrossEntropy + λ * Σ gates`. The L1 norm encourages gates to become exactly zero, producing a sparse network.

3. **λ Trade-off** — Higher λ → more pruning (higher sparsity) but potentially lower accuracy. The script trains with multiple λ values to demonstrate this trade-off.

## Project Structure

```
├── self_pruning_network.py   # Main script (all code in one file)
├── report.md                 # Analysis report with results
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── results/                  # Generated outputs
│   ├── gate_distribution_lambda_*.png
│   ├── training_curves.png
│   └── results.json
└── data/                     # CIFAR-10 (auto-downloaded)
```

## Setup & Run

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
pip install -r requirements.txt
```

### Run Training

```bash
# Default settings (30 epochs, λ = [1e-4, 1e-3, 1e-2])
python self_pruning_network.py

# Custom settings
python self_pruning_network.py --epochs 50 --lambdas 1e-5 5e-4 1e-3 5e-3 1e-2

# Quick test run
python self_pruning_network.py --epochs 5
```

### Command-Line Arguments

| Argument       | Default            | Description                        |
|----------------|--------------------|------------------------------------|
| `--epochs`     | 30                 | Number of training epochs          |
| `--batch-size` | 128                | Training batch size                |
| `--lr`         | 1e-3               | Learning rate                      |
| `--lambdas`    | 1e-4 1e-3 1e-2     | Lambda values for sparsity penalty |
| `--output-dir` | results            | Output directory for plots/results |

## Results (30 epochs, MPS/Apple Silicon)

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|:-----------------:|:------------------:|
| 1e-4   | 83.06             | 87.85              |
| 1e-3   | 83.87             | 99.91              |
| 1e-2   | 84.23             | 99.96              |

*See `report.md` for detailed analysis, per-layer breakdown, and gate distribution plots.*

## Author

Built for the Tredence Analytics AI Engineering Internship 2025 case study.
