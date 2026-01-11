# kxa_matrix.py

## Purpose

**Kernel matrix computation for inference** (cross-kernel). Computes kernel similarities between new samples (x) and training samples (a). Used during autoencoder filtering/prediction.

## Key Concepts

### 1. Cross-Kernel Matrix
- **Query vs Training**: New samples (x) vs training samples (a)
- **Gaussian Kernel**: Same formula as training kernel
- **Asymmetric**: K(x, a) ≠ K(a, x) (different sample sets)

### 2. Weighted Distance
- **Weight Matrix**: Same as training (sqrt of weights)
- **Vectorized**: Efficient matrix operations
- **Efficient**: Single matrix multiplication

## Technical Details

### Input
- **x_matrix**: Shape `(n, N_new)` - new samples
- **a_matrix**: Shape `(n, M)` - training samples
- **sqrt_weights_matrix**: Shape `(n, n)` - square root of weight matrix
- **kerneltype**: "gaussian" (only supported type)

### Processing Steps

1. **Weighted Projection**:
   ```python
   Wx = sqrt_weights_matrix @ x_matrix  # (n, N_new)
   Wa = sqrt_weights_matrix @ a_matrix  # (n, M)
   ```

2. **Distance Matrix**:
   ```python
   dist_mat = distance_matrix(Wx.T, Wa.T)  # (N_new, M)
   ```

3. **Kernel Matrix**:
   ```python
   Kxa = exp(-0.5/n * dist_mat)  # (N_new, M)
   ```

### Output
- **Kxa**: Shape `(N_new, M)` - cross-kernel matrix

## Why It's Used

1. **Inference**: Compute kernel values for new samples
2. **Autoencoder Filtering**: Distance computation via kernel
3. **KAHM Prediction**: Used in KAHM regression prediction

## Integration with Project

- **Used By**: `autoencoder_filtering_extended.py`
- **Computes**: Query-to-training kernel matrix
- **Purpose**: Enable inference with trained autoencoder

## Mathematical Foundation

Gaussian cross-kernel:
```
K(x_i, a_j) = exp(-0.5/n * ||W(x_i - a_j)||²)
```

Where:
- x_i: New sample
- a_j: Training sample
- W: sqrt(weight_matrix)

## Usage Context

Called during autoencoder filtering to compute distances from new samples to training samples.

## Performance Characteristics

- **Time**: O(N_new × M × n) - linear in both sample sets
- **Memory**: O(N_new × M) for kernel matrix
- **Scalability**: Good for moderate batch sizes
- **Efficiency**: Vectorized distance computation

