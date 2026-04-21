# Self-Pruning Neural Network — Report

## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

### The Mechanism

Each weight `w_ij` in our PrunableLinear layers has an associated learnable gate score `s_ij`. During the forward pass, we compute:

```
gate_ij = sigmoid(s_ij)        # maps s_ij to (0, 1)
effective_weight_ij = w_ij * gate_ij
```

The total training loss is:

```
L_total = L_classification + λ * Σ gate_ij
```

The L1 penalty term (`Σ gate_ij`) is simply the sum of all gate activations. Since `sigmoid(s)` is always positive, the L1 norm reduces to a plain sum.

### L1 vs L2: Why L1 Creates True Sparsity

This is the critical distinction:

```
L1 penalty gradient = λ          (constant, regardless of gate value)
L2 penalty gradient = 2λ * gate  (proportional — shrinks as gate gets small)
```

**L2 (Ridge-style):** As a gate value approaches zero, its gradient `2λ * gate` also approaches zero. The penalty weakens exactly when it needs to deliver the final push. Weights get *small* but never *exactly* zero.

**L1 (Lasso-style):** The gradient is a constant `λ` regardless of the current gate value. Even when a gate is at 0.001, it receives the same downward pressure as a gate at 0.5. This constant force pushes gates all the way to *exactly* zero — creating **true sparsity**.

This is the same principle that makes LASSO regression create sparse solutions while Ridge regression does not.

### Bimodal Distribution

The interplay between the classification loss and the L1 penalty creates a natural competition:
- For **unimportant weights**: the L1 penalty dominates → gate is driven to 0
- For **important weights**: the classification loss gradient overwhelms the penalty → gate stays open

This produces the characteristic **bimodal distribution**: a large spike near 0 (pruned connections) and a cluster of surviving values (essential connections).

### Why Sigmoid for Gates?

`gate_scores` can be any real number (-∞ to +∞). Sigmoid squashes them to (0, 1):
- **0** = "prune this weight completely"
- **1** = "keep this weight at full strength"
- Sigmoid is smooth and differentiable everywhere, so gradients flow cleanly through both `weight` and `gate_scores` during backpropagation

---

## 2. Architecture

### Network Design

```
Feature Extractor (standard Conv layers — unpruned):
  Conv2d(3→32, 3×3, pad=1) → BatchNorm → ReLU → MaxPool(2)
  Conv2d(32→64, 3×3, pad=1) → BatchNorm → ReLU → MaxPool(2)
  Conv2d(64→64, 3×3, pad=1) → BatchNorm → ReLU → MaxPool(2)
  → Output: 64 × 4 × 4 = 1024 features

Classifier (PrunableLinear layers — self-pruning):
  PrunableLinear(1024→256) → BatchNorm → ReLU → Dropout(0.3)
  PrunableLinear(256→128)  → BatchNorm → ReLU → Dropout(0.3)
  PrunableLinear(128→10)   → (output logits)

Total prunable gates: 296,192
```

Conv layers handle spatial feature extraction (keeping them unpruned preserves spatial structure), while the PrunableLinear layers in the classifier head demonstrate the self-pruning mechanism.

---

## 3. Experimental Setup

- **Dataset**: CIFAR-10 (50,000 train / 10,000 test images, 32×32 RGB, 10 classes)
- **Optimizer**: Adam with lr=1e-3 (weights) and lr=1e-2 (gate scores)
- **Schedule**: Cosine annealing over 30 epochs
- **Sparsity threshold**: gate < 0.01 is considered pruned
- **Seed**: 42 (for reproducibility)
- **Data augmentation**: RandomCrop(32, pad=4), RandomHorizontalFlip, standard CIFAR-10 normalisation

---

## 4. Results

### Summary Table

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) | Active Weights |
|:----------:|:-----------------:|:------------------:|:--------------:|
| **1e-4**   | **83.06**         | **87.85**          | 36,048 / 296,192 |
| **1e-3**   | **83.87**         | **99.91**          | ~267 / 296,192   |
| **1e-2**   | **84.23**         | **99.96**          | ~118 / 296,192   |

### Per-Layer Sparsity Breakdown

| Layer | Shape | Weights | λ = 1e-4 | λ = 1e-3 | λ = 1e-2 |
|:-----:|:-----:|:-------:|:--------:|:--------:|:--------:|
| fc1   | 256×1024 | 262,144 | 90.1% | 100.0% | 100.0% |
| fc2   | 128×256  | 32,768  | 72.3% | 99.9%  | 100.0% |
| fc3   | 10×128   | 1,280   | 28.3% | 81.5%  | 90.8%  |

### Analysis of the Lambda Trade-off

**λ = 1e-4 (Low — moderate pruning):**
The weakest penalty still prunes **87.85%** of FC weights while maintaining 83.06% accuracy. The bimodal gate distribution is clearly visible, with a large spike at 0 and a meaningful tail of surviving connections. This lambda value best demonstrates the self-pruning principle — the network identifies which connections are truly necessary.

**λ = 1e-3 (Medium — aggressive pruning):**
Near-complete pruning at **99.91%** with *higher* accuracy than λ=1e-4 (83.87%). Only ~267 weights survive out of 296K. The sparsity penalty acts as a powerful regularizer, preventing overfitting — similar to dropout but more principled (it learns *which* connections to remove rather than removing randomly).

**λ = 1e-2 (High — maximum pruning):**
Extreme pruning at **99.96%** with the *highest* accuracy (84.23%). Only ~118 FC weights remain active. This reveals that the convolutional feature extractor alone carries almost all the classification power — the FC classifier is mostly redundant. This is an important architectural insight.

**Key finding:** In this architecture, higher λ *improves* accuracy because sparsity regularization prevents overfitting. The FC layers were massively over-parameterized, and pruning them acts as a form of structural regularization.

---

## 5. Gate Value Distribution

### Best Visualization Model (λ = 1e-4)

The histogram below shows the classic **bimodal distribution** expected from a successful self-pruning network:
- A massive spike at **gate ≈ 0** (260,202 pruned gates, 87.8%)
- A long tail of values **between 0.1–0.9** (35,990 retained gates, 12.2%)

![Gate Distribution — λ = 1e-4](results/gate_distribution_lambda_0.0001.png)

The λ=1e-4 model best illustrates the bimodal pattern because it retains enough active gates (~36K) to show the distribution tail clearly.

### Higher Lambda Distributions

Higher λ values push nearly all gates to zero:

![Gate Distribution — λ = 1e-3](results/gate_distribution_lambda_0.001.png)

![Gate Distribution — λ = 1e-2](results/gate_distribution_lambda_0.01.png)

### Training Curves

The plots below show how test accuracy and sparsity evolve during training:

![Training Curves](results/training_curves.png)

**Notable observations:**
- Sparsity ramps up within the first 5 epochs, then stabilizes
- λ=1e-4 shows a more gradual sparsity increase, reaching ~88% by epoch 30
- All three λ values converge to similar final accuracies (~83-84%), despite vastly different sparsity levels

### Lambda Trade-off

![Lambda Trade-off](results/lambda_tradeoff.png)

---

## 6. Self-Pruning vs Post-Training Pruning

| Aspect | Self-Pruning (this work) | Post-Training Pruning |
|--------|:------------------------:|:---------------------:|
| **Process** | Single training pass | Train → Prune → Fine-tune |
| **Method** | Learned gates (differentiable) | Magnitude thresholding |
| **Efficiency** | One-pass, integrated | Multi-stage pipeline |
| **Adaptability** | Architecture adapts during learning | Architecture fixed during training |
| **Sparsity objective** | Part of loss function | Post-hoc heuristic |

Self-pruning is more efficient because the network jointly optimizes for classification accuracy AND sparsity in a single training pass, rather than requiring separate pruning and fine-tuning stages.

---

## 7. Limitations and Future Work

1. **Unstructured vs Structured pruning:** Our approach prunes individual weights (unstructured). Structured pruning — removing entire neurons or channels — would give better hardware speedup since modern GPUs are optimized for dense matrix operations.

2. **Conv layer pruning:** We only prune FC layers. Extending to conv layers (where `gate_scores` matches the conv weight shape `(C_out, C_in, kH, kW)`) would test the method more thoroughly.

3. **Per-layer lambda:** A single λ applies equal pruning pressure everywhere. Learning per-layer λ values or using an adaptive schedule would allow the network to prune redundant layers more while preserving critical ones.

4. **CIFAR-10 simplicity:** CIFAR-10 is a relatively easy benchmark. Testing on larger datasets (ImageNet, CIFAR-100) with deeper architectures would better demonstrate the practical value of self-pruning.

5. **Comparison with other methods:** A thorough comparison with magnitude pruning, lottery ticket hypothesis, and structured pruning methods would contextualize our results.

---

## 8. Conclusion

The self-pruning neural network successfully demonstrates that:

1. **Learnable gates** can identify unnecessary connections during training — no post-hoc pruning needed
2. **L1 regularisation** on gate activations effectively drives most gates to exactly zero
3. **87–99.96% of FC weights can be pruned** with negligible accuracy loss (actually *improving* accuracy)
4. The **λ hyperparameter** controls the sparsity-accuracy trade-off
5. Sparsity regularization doubles as a **regularizer**, improving generalization

The approach eliminates the need for separate pruning and fine-tuning phases, producing a naturally sparse network during a single training run — ideal for deploying models under memory and compute constraints.
