# distance_matrix.py

## Purpose

**Computes squared Euclidean distance matrix** between two sets of samples. Efficient vectorized implementation used in kernel matrix computation.

## Key Concepts

### 1. Squared Euclidean Distance
- **Formula**: `||a - b||² = sum((a_i - b_i)²)`
- **Efficient**: Vectorized matrix operations
- **Symmetric**: Distance from A to B same as B to A

### 2. Vectorized Computation
- **Matrix Operations**: Uses matrix multiplication instead of loops
- **Memory Efficient**: Avoids intermediate arrays
- **Fast**: Leverages BLAS operations

## Technical Details

### Input
- **A**: Shape `(numA, d)` - first set of samples
- **B**: Shape `(numB, d)` - second set of samples

### Processing Steps

1. **Compute Squared Norms**:
   ```python
   A_sq = sum(A², axis=1, keepdims=True)  # (numA, 1)
   B_sq = sum(B², axis=1, keepdims=True).T  # (1, numB)
   ```

2. **Compute Pairwise Distances**:
   ```python
   distMat = A_sq + B_sq - 2 * (A @ B.T)  # (numA, numB)
   ```

3. **Check Dimensions**:
   - Returns empty matrix if dimensions don't match

### Output
- **distMat**: Shape `(numA, numB)` - squared distances
- **Empty**: `(0, 0)` if dimensions don't match

## Why It's Used

1. **Kernel Computation**: Used in kernel matrix computation
2. **Distance Metrics**: Core distance computation
3. **Efficiency**: Fast vectorized implementation

## Integration with Project

- **Used By**: `kxa_matrix.py`, `kxx_matrix.py`
- **Computes**: Distance matrices for kernel computation
- **Purpose**: Enable efficient kernel matrix computation

## Mathematical Foundation

Squared Euclidean distance via matrix operations:
```
||a_i - b_j||² = ||a_i||² + ||b_j||² - 2 a_i · b_j
```

Vectorized:
```
D = A² + B² - 2 A B^T
```

Where:
- A²: Squared row norms (broadcast)
- B²: Squared row norms (broadcast)
- A B^T: Dot products

## Usage Context

Called internally by kernel matrix computation functions to compute distances.

## Performance Characteristics

- **Time**: O(numA × numB × d) - quadratic in sample sets
- **Memory**: O(numA × numB) for distance matrix
- **Efficiency**: Uses optimized BLAS operations
- **Scalability**: Good for moderate sample sets

