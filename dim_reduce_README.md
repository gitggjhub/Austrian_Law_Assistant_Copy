# dim_reduce.py

## Purpose

**Principal Component Analysis (PCA) implementation** for dimensionality reduction. Computes the top-k principal components of centered data via eigendecomposition of the covariance matrix.

## Key Concepts

### 1. PCA Computation
- **Centering**: Subtract mean from each feature
- **Covariance**: Compute covariance matrix
- **Eigendecomposition**: Find eigenvectors (principal components)
- **Projection**: Project data onto top-k components

### 2. Eigenvalue Filtering
- **Threshold**: Only keep eigenvalues > machine epsilon
- **Rank**: Maximum dimension is number of positive eigenvalues
- **Stability**: Prevents numerical issues

### 3. Output Format
- **Projected Data**: Data in reduced subspace
- **Principal Components**: Projection matrix (can reconstruct)

## Technical Details

### Input
- **y_data**: Shape `(D, N)` - D features, N samples (columns are samples)
- **n**: Requested subspace dimension

### Processing Steps

1. **Center Data**:
   ```python
   data = y_data - y_data.mean(axis=1, keepdims=True)
   ```

2. **Compute Covariance**:
   ```python
   covariance = (1/(N-1)) * (data @ data.T)
   ```

3. **Eigendecomposition**:
   ```python
   eigvals, eigvecs = np.linalg.eigh(covariance)
   ```

4. **Sort by Eigenvalue**:
   - Largest eigenvalues first
   - Corresponding eigenvectors

5. **Filter Valid Eigenvalues**:
   - Only keep eigenvalues > machine epsilon
   - Maximum dimension = number of valid eigenvalues

6. **Project**:
   ```python
   PC = eigvecs[:, :n_eff]  # Principal components
   y_data_n_subspace = PC.T @ y_data  # Projection
   ```

### Output
- **y_data_n_subspace**: Shape `(n_eff, N)` - projected data
- **PC**: Shape `(D, n_eff)` - principal components (projection matrix)

## Why It's Used

1. **Dimensionality Reduction**: Reduce feature space
2. **Variance Preservation**: Keep most informative directions
3. **Building Block**: Used by autoencoders
4. **Efficiency**: Smaller representations are faster

## Integration with Project

- **Used By**: `autoencoder.py` for subspace projection
- **Called From**: Autoencoder training pipeline
- **Purpose**: Learn compact representation

## Key Features

### Numerical Stability
- **Epsilon Filtering**: Removes near-zero eigenvalues
- **Proper Covariance**: Uses (N-1) denominator
- **Symmetric Eigensolver**: Uses `eigh` (more stable)

### Adaptive Dimension
- **Effective Dimension**: Clips to available rank
- **Prevents Errors**: Won't request more than available
- **Returns Actual**: Reports effective dimension used

## Design Decisions

1. **Why Eigh?**
   - Covariance is symmetric
   - More stable than `eig`
   - Faster for symmetric matrices

2. **Why Center?**
   - PCA assumes zero mean
   - Maximizes variance captured
   - Standard practice

3. **Why Eigenvalue Filtering?**
   - Removes numerical noise
   - Prevents division by zero
   - Improves stability

## Mathematical Foundation

PCA finds projection P that:
- Maximizes variance: `var(P^T y)`
- Orthonormal: `P^T P = I`
- Ordered: Components sorted by variance

Solution via eigendecomposition:
```
Σ = (1/(N-1)) (Y - μ)(Y - μ)^T  # Covariance
Σ = U Λ U^T                      # Eigendecomposition
P = U[:, :k]                     # Top-k components
Z = P^T Y                        # Projection
```

## Usage Example

```python
from dim_reduce import dim_reduce

y_data = ...  # (D, N)
subspace_dim = 20

y_projected, PC = dim_reduce(y_data, subspace_dim)
# y_projected: (20, N)
# PC: (D, 20)
```

## Performance Characteristics

- **Time**: O(D² × N) for covariance, O(D³) for eigendecomposition
- **Memory**: O(D²) for covariance matrix
- **Scalability**: Good for D < 10,000
- **Quality**: Optimal linear dimensionality reduction

