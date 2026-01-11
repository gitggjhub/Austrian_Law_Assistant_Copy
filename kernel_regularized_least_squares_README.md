# kernel_regularized_least_squares.py

## Purpose

**Kernel regression solver** using regularized least squares. Solves the kernel regression problem to find reconstruction weights. Used in autoencoder training.

## Key Concepts

### 1. Regularized Least Squares
- **Problem**: Find weights to reconstruct target from kernel similarities
- **Regularization**: Prevents overfitting (lambda parameter)
- **Iterative**: Lambda adapts to data

### 2. Adaptive Regularization
- **Initial Lambda**: Based on target variance
- **Updates**: Iteratively adjusts based on reconstruction error
- **Convergence**: Stops when lambda stabilizes

### 3. Matrix Inversion
- **Kernel + Lambda**: (λI + K)^(-1)
- **Regularized**: Lambda prevents singular matrices
- **Stable**: Numerically stable inversion

## Technical Details

### Input
- **KernelMatrix**: Shape `(N, N)` - kernel matrix (Gram matrix)
- **LabelsMatrix**: Shape `(M, N)` - target labels/embeddings
- **tol**: Convergence tolerance (default: 1e-3)
- **max_iter**: Maximum iterations (default: 100)

### Processing Steps

1. **Initialize Lambda**:
   ```python
   tv0 = LabelsMatrix.size
   tv1 = sum(LabelsMatrix²) / tv0
   tau = 2 * tv1
   e = 0.5 * tv1
   lambda = tau + e
   ```

2. **Iterate Until Convergence**:
   ```python
   while (lambda_change > tol) and (iter < max_iter):
       B = inv(lambda * I + KernelMatrix)
       temp = KernelMatrix @ B
       residual = LabelsMatrix - LabelsMatrix @ temp.T
       tv = sum(residual²)
       lambda_new = tau + (tv / tv0)
       lambda_change = abs(lambda_new - lambda)
       lambda = lambda_new
   ```

3. **Return Inverse**:
   - B: Regularized inverse of kernel matrix
   - Used for reconstruction weights

### Output
- **B**: Shape `(N, N)` - inverse matrix (λI + K)^(-1)

## Why It's Used

1. **Reconstruction**: Finds optimal weights for reconstruction
2. **Regularization**: Prevents overfitting
3. **Adaptive**: Lambda adapts to data complexity
4. **Stable**: Regularization ensures numerical stability

## Integration with Project

- **Used By**: `autoencoder.py` during training
- **Solves**: Kernel regression problem
- **Output**: Reconstruction weights

## Mathematical Foundation

Kernel regression problem:
```
min_B ||Y - Y K B^T||² + λ ||B||²
```

Solution:
```
B = (λI + K)^(-1)
```

Where:
- Y: Target embeddings
- K: Kernel matrix
- B: Reconstruction weights
- λ: Regularization parameter (adaptive)

## Usage Context

Called internally by `autoencoder()` to solve kernel regression and get reconstruction weights.

## Performance Characteristics

- **Time**: O(N³) per iteration (matrix inversion)
- **Iterations**: Typically 5-20 iterations
- **Memory**: O(N²) for kernel and inverse matrices
- **Scalability**: Limited by N³ computation cost

