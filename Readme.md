# Self-Pruning Neural Network

## Overview

This project implements a self-pruning neural network where each weight is associated with a learnable gate. The model learns to remove unnecessary connections during training.

## Key Idea

Each weight is multiplied by a gate:

**Effective Weight = Weight × Sigmoid(Gate Score)**

If the gate approaches zero, the connection is effectively pruned.

---

## Methodology

### Prunable Layer

* Custom `PrunableLinear` layer
* Each weight has a learnable gate parameter
* Sigmoid ensures gate values between 0 and 1

### Loss Function

Total Loss = CrossEntropyLoss + λ × SparsityLoss

* SparsityLoss = mean of (gates²)
* Encourages gates to move towards zero

---

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 0.1    | 31.28%   | 2.02%    |
| 1.0    | 34.98%   | 4.09%    |
| 5.0    | 34.50%   | 4.79%    |

---

## Observations

* Increasing λ increases sparsity (more pruning)
* Moderate pruning improves generalization slightly
* Higher λ leads to diminishing returns in sparsity

---

## Gate Distribution Visualization

### Lambda = 0.1

![Lambda 0.1](graph_lambda_0.1.png)

### Lambda = 1.0

![Lambda 1.0](graph_lambda_1.0.png)

### Lambda = 5.0

![Lambda 5.0](graph_lambda_5.0.png)

---

## Key Insight

The model successfully learns to prune less important connections while maintaining performance, demonstrating effective self-pruning behavior.

---

## How to Run

```bash
pip install torch torchvision matplotlib
python self_pruning_nn.py
```

---
