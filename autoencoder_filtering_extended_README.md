# autoencoder_filtering_extended.py

## Purpose

**Computes reconstruction and distance** for new samples using a trained autoencoder. This is the **inference step** of autoencoder-based distance computation, used in KAHM regression.

## Key Concepts

### 1. Reconstruction Process

- **Project to Subspace**: Project new input using autoencoder's PCA
- **Kernel Regression**: Use kernel similarities to training samples
- **Weighted Combination**: Reconstruct using training embeddings
- **Normalization**: Normalize weights to sum to 1

### 2. Distance Computation

- **Euclidean Distance**: L2 norm of reconstruction error
- **Cosine Distance**: Angular distance between reconstruction and original
- **Combined Distance**: Folding/product/minimum/maximum combination

### 3. Distance Types

- **folding**: sqrt((d1² + d2²)/2) - average of squared distances
- **product**: d1 × d2 - multiplicative combination
- **minimum**: min(d1, d2) - minimum distance
- **maximum**: max(d1, d2) - maximum distance
- **cosine**: d2 only - cosine distance only

## Technical Details

### Input

- **y_data_new**: Shape `(D, N_new)` - new samples
- **AE**: Autoencoder dictionary with components:
  - `PC`: Projection matrix `(D, subspace_dim)`
  - `y_data_n_subspace`: Training samples in subspace
  - `sqrt_weights_matrix`: Weight matrix square root
  - `kerneltype`: Kernel type
  - `B`: Reconstruction weights `(N_train, N_train)`
  - `y_data`: Original training samples `(D, N_train)`
- **distance_type**: "folding", "product", "minimum", "maximum", or "cosine"

### Processing Steps

1. **Project to Subspace**:

   ```python
   x_data = PC.T @ y_data_new  # (subspace_dim, N_new)
   ```

2. **Compute Kernel** (batch if large):

   ```python
   Kxa = kxa_matrix(x_data, AE["y_data_n_subspace"], ...)
   # Shape: (N_new, N_train)
   ```

3. **Reconstruct**:

   ```python
   weights = Kxa @ AE["B"]  # (N_new, N_train)
   weights = weights / weights.sum(axis=1, keepdims=True)  # Normalize
   hat_y_data = AE["y_data"] @ weights.T  # (D, N_new)
   ```

4. **Compute Distances**:

   ```python
   diff = hat_y_data - y_data_new
   distance_1 = 1 - exp(-||diff||)  # Euclidean-based

   cos_sim = dot(hat_y_data, y_data_new) / (||hat_y|| × ||y_new||)
   distance_2 = arccos(cos_sim) / π  # Cosine-based
   ```

5. **Combine** (based on distance_type):
   - folding: sqrt((d1² + d2²)/2)
   - product: d1 × d2
   - minimum: min(d1, d2)
   - maximum: max(d1, d2)
   - cosine: d2

### Output

- **hat_y_data**: Shape `(D, N_new)` - reconstructed embeddings
- **distance**: Shape `(N_new,)` - distance for each sample

## Why It's Used

1. **Distance Computation**: Measures how well new sample fits cluster
2. **KAHM Inference**: Used in KAHM regression to compute cluster distances
3. **Reconstruction**: Can reconstruct embeddings (optional)

## Integration with Project

- **Used By**: `combine_multiple_autoencoders_extended.py`, `kahm_regression.py`
- **Computes**: Distance from new sample to trained autoencoder
- **Purpose**: Core inference operation

## Key Features

### Batching

- **Large N_new**: Processes in chunks of 1000
- **Memory Efficient**: Reduces peak memory usage
- **Progress**: Can show progress for large batches

### Distance Normalization

- **Range**: Distances in [0, 1]
- **Euclidean**: Transformed via exponential
- **Cosine**: Normalized to [0, 1]

### Safety

- **Division by Zero**: Handles zero-weight cases
- **Cosine Clipping**: Clips to [-1, 1] range
- **Numerical Stability**: Uses safe operations

## Design Decisions

1. **Why Two Distances?**

   - Euclidean captures magnitude differences
   - Cosine captures angular differences
   - Combined captures both aspects

2. **Why Weighted Reconstruction?**

   - Kernel regression learns optimal weights
   - Smooth interpolation between training samples
   - Better than nearest neighbor

3. **Why Normalize Weights?**
   - Ensures valid probability distribution
   - Prevents scaling issues
   - Standard in kernel regression

## Mathematical Foundation

Reconstruction via kernel regression:

```
x = P^T y_new                    # Project
K = kxa_matrix(x, x_train, ...)  # Kernel
w = (K @ B) / sum(K @ B)         # Normalized weights
y_hat = y_train @ w^T            # Reconstruct
```

Distance:

```
d1 = 1 - exp(-||y_hat - y_new||)  # Euclidean-based
d2 = arccos(cos(y_hat, y_new)) / π  # Cosine-based
d = combine(d1, d2)                # Combined
```

## Usage Context

Called for each output cluster in KAHM regression to compute distance from query to cluster.

## Performance Characteristics

- **Time**: O(N_new × N_train × D) - quadratic in training size
- **Memory**: O(N_new × N_train) for kernel matrix
- **Scalability**: Limited by N_train² memory
- **Batching**: Reduces peak memory for large N_new
