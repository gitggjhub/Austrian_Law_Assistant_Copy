# kxx_matrix.py

## Purpose

**Kernel matrix computation for training** (Gram matrix). Computes pairwise kernel similarities between all training samples. Used during autoencoder training.

## Key Concepts

### 1. Gaussian Kernel
- **Formula**: `K(x_i, x_j) = exp(-0.5/n * distance²)`
- **Distance**: Mahalanobis-like distance using weight matrix
- **Symmetric**: K(x_i, x_j) = K(x_j, x_i)

### 2. Weight Matrix
- **Mahalanobis Distance**: Uses inverse covariance as weights
- **Normalized**: Scaled by feature dimension (n)
- **Efficient**: Vectorized computation

## Technical Details

### Input
- **x_matrix**: Shape `(n, N)` - n features, N samples (columns are samples)
- **weights_matrix**: Shape `(n, n)` - weight/precision matrix
- **kerneltype**: "gaussian" (only supported type)

### Processing Steps

1. **Pairwise Distance**:
   ```python
   for i in range(N-1):
       for j in range(i+1, N):
           delta = x_matrix[:, i] - x_matrix[:, j]
           dist² = delta.T @ weights_matrix @ delta
           Kxx[i, j] = exp(-0.5/n * dist²)
           Kxx[j, i] = Kxx[i, j]  # Symmetry
   ```

2. **Diagonal**:
   - Diagonal is 1 (self-similarity)
   - Set implicitly via initialization

### Output
- **Kxx**: Shape `(N, N)` - symmetric kernel matrix

## Why It's Used

1. **Training**: Builds kernel matrix for kernel regression
2. **Autoencoder**: Used in autoencoder training
3. **Regularized Least Squares**: Input to kernel regression solver

## Integration with Project

- **Used By**: `autoencoder.py` during training
- **Computes**: Training kernel matrix (Gram matrix)
- **Purpose**: Enable kernel regression reconstruction

## Mathematical Foundation

Gaussian kernel with Mahalanobis distance:
```
K(x_i, x_j) = exp(-0.5/n * (x_i - x_j)^T W (x_i - x_j))
```

Where:
- W: Weight matrix (inverse covariance)
- n: Feature dimension
- Distance: Mahalanobis-like distance

## Usage Context

Called internally by `autoencoder()` to build kernel matrix for kernel regression.

## Performance Characteristics

- **Time**: O(N² × n²) - quadratic in samples
- **Memory**: O(N²) for kernel matrix
- **Scalability**: Limited by N² memory
- **Optimization**: Could be vectorized further

