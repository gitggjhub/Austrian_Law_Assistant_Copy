# autoencoder.py

## Purpose

**Basic autoencoder implementation** using PCA-based dimensionality reduction and kernel regression. This is the core building block of KAHM, used to learn subspace representations for each output cluster.

## Key Concepts

### 1. Autoencoder Architecture
```
Input Embeddings (D dimensions)
    ↓
PCA Dimensionality Reduction (to subspace_dim dimensions)
    ↓
Kernel Matrix Computation (Gaussian kernel)
    ↓
Kernel Regularized Least Squares (reconstruction weights)
    ↓
Reconstructed Embeddings (D dimensions)
```

### 2. Subspace Projection
- **PCA**: Principal Component Analysis
- **Subspace Dimension**: Typically 20-50 (much less than D)
- **Preserves Variance**: Captures main directions
- **Efficient**: Smaller representation

### 3. Kernel Regression
- **Gaussian Kernel**: `exp(-0.5/n * distance²)`
- **Weighted Combination**: Reconstruct using training samples
- **Regularized**: Prevents overfitting

### 4. Weight Matrix
- **Inverse Covariance**: Mahalanobis-like distance
- **Square Root**: Used in kernel computation
- **Adaptive**: Learned from data

## Technical Details

### Input/Output
- **Input**: `y_data` shape `(D, N)` - columns are samples
- **Subspace Dimension**: Requested dimension (clipped to N-1)
- **Output**: Dictionary with components

### Processing Steps

1. **Dimensionality Reduction**:
   - Center data (subtract mean)
   - Compute covariance matrix
   - Eigendecomposition
   - Project to top-k components

2. **Range Check**:
   - Ensure each dimension has sufficient range
   - Shrink subspace_dim if needed

3. **Weight Matrix**:
   - Covariance of projected data
   - Inverse (or pseudo-inverse)
   - Square root decomposition

4. **Kernel Regression**:
   - Build kernel matrix (training samples)
   - Solve regularized least squares
   - Get reconstruction weights

### Output Structure
```python
{
    "y_data_n_subspace": (subspace_dim, N),  # Projected data
    "PC": (D, subspace_dim),                  # Projection matrix
    "kerneltype": "Gaussian",
    "B": (N, N),                              # Reconstruction weights
    "y_data": (D, N),                         # Original data
    "sqrt_weights_matrix": (subspace_dim, subspace_dim)  # Weight matrix
}
```

## Why It's Used

1. **Subspace Learning**: Learn compact representation
2. **Reconstruction**: Measure how well input fits cluster
3. **Distance Computation**: Used in autoencoder filtering
4. **Building Block**: Core of KAHM architecture

## Integration with Project

- **Used By**: `parallel_autoencoders.py`, `autoencoder_filtering_extended.py`
- **Dependencies**: `dim_reduce.py`, `kxx_matrix.py`, `kernel_regularized_least_squares.py`
- **Purpose**: Per-cluster representation learning

## Key Features

### Adaptive Dimension
- **Clips to N-1**: Prevents overfitting
- **Range Check**: Ensures each dimension is informative
- **Minimal Range**: Default 1e-3

### Kernel Regression
- **Gaussian Kernel**: Smooth, local
- **Regularized**: Lambda adapts to data
- **Reconstruction**: Weighted combination of training samples

### Weight Matrix
- **Inverse Covariance**: Mahalanobis distance
- **Square Root**: For kernel computation
- **Eigenvalue Clipping**: Ensures positive semi-definite

## Design Decisions

1. **Why PCA?**
   - Standard dimensionality reduction
   - Preserves variance
   - Efficient computation

2. **Why Kernel Regression?**
   - Nonlinear reconstruction
   - Local weighting
   - Smooth interpolation

3. **Why Subspace Dimension < D?**
   - Cluster-specific manifold is lower-dimensional
   - Reduces overfitting
   - More efficient

## Mathematical Foundation

Autoencoder learns:
- **Projection**: P: R^D → R^d (d < D)
- **Reconstruction**: R: R^d → R^D
- **Objective**: Minimize reconstruction error

Kernel regression:
```
K(x_i, x_j) = exp(-0.5/n * ||W(x_i - x_j)||²)
B = (λI + K)^(-1)  # Regularized inverse
y_hat = y_train @ B  # Reconstruction
```

## Usage Context

Typically used via `parallel_autoencoders()` which:
1. Clusters input data
2. Trains one autoencoder per cluster
3. Returns list of autoencoders

## Performance Characteristics

- **Time**: O(N² × D) for kernel matrix
- **Memory**: O(N²) for kernel matrix
- **Scalability**: Limited by kernel matrix size
- **Quality**: Good for small-medium clusters

