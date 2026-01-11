# combine_multiple_autoencoders_extended.py

## Purpose

**Combines distances from multiple autoencoders** by taking the minimum distance across all autoencoders. Used in KAHM regression when multiple autoencoders are associated with a single output cluster.

## Key Concepts

### 1. Multiple Autoencoders
- **Per-Block**: Each cluster block may have its own autoencoder
- **Parallel Training**: Multiple autoencoders trained in parallel
- **Combination**: Need to combine distances from all autoencoders

### 2. Minimum Distance
- **Strategy**: Take minimum distance across autoencoders
- **Interpretation**: Best fit among all autoencoders
- **Efficient**: Simple min operation

## Technical Details

### Input
- **y_data_new**: Shape `(D, N_new)` - new samples
- **AE_arr**: List of autoencoder dictionaries (or lists of autoencoders)
- **distance_type**: Distance combination type ("folding", etc.)

### Processing Steps

1. **Compute Distances**:
   ```python
   for each AE in AE_arr:
       _, dist = autoencoder_filtering_extended(y_data_new, AE, distance_type)
       distance_matrix[i, :] = dist
   ```

2. **Take Minimum**:
   ```python
   distance = min(distance_matrix, axis=0)  # Per sample
   ```

### Output
- **distance**: Shape `(N_new,)` - minimum distance for each sample

## Why It's Used

1. **Block Combination**: When clusters have multiple blocks
2. **Best Fit**: Minimum distance = best matching autoencoder
3. **Simplicity**: Simple combination strategy

## Integration with Project

- **Used By**: `kahm_regression.py` when combining per-cluster distances
- **Handles**: Multiple autoencoders per cluster
- **Purpose**: Unified distance computation

## Key Features

### Efficient Combination
- **Minimum**: Simple min operation
- **Vectorized**: Operates on entire arrays
- **Fast**: O(C × N_new) where C = number of autoencoders

### Flexibility
- **Any Distance Type**: Works with all distance combination types
- **Any Number of AEs**: Handles arbitrary number of autoencoders
- **Consistent**: Same distance type used for all AEs

## Design Decisions

1. **Why Minimum?**
   - Best fit interpretation
   - Simple and fast
   - Conservative (best case)

2. **Why Not Average?**
   - Minimum gives best match
   - Average might dilute good matches
   - Consistent with nearest neighbor philosophy

## Mathematical Foundation

Given multiple autoencoders AE₁, AE₂, ..., AE_C:
```
d_i = distance(y_new, AE_i)  # Distance to i-th AE
d = min(d_1, d_2, ..., d_C)  # Minimum distance
```

## Usage Context

Called in KAHM regression when a cluster has multiple associated autoencoders (from `parallel_autoencoders`).

## Performance Characteristics

- **Time**: O(C × N_new × N_train × D) - linear in number of AEs
- **Memory**: O(C × N_new) for distance matrix
- **Scalability**: Limited by C × N_new memory

