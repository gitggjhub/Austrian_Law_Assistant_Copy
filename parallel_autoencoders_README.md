# parallel_autoencoders.py

## Purpose

**Trains multiple autoencoders in parallel** by clustering input data and training one autoencoder per cluster. This is used in KAHM training to learn per-cluster representations.

## Key Concepts

### 1. Block-Based Clustering
- **Nb Parameter**: Block size (samples per cluster)
- **N_clusters**: `round(N / Nb)`
- **Uniform Splits**: Distributes samples evenly across clusters

### 2. Per-Cluster Training
- **One Autoencoder Per Cluster**: Learns cluster-specific representation
- **Parallel Training**: Can train clusters in parallel (if n_jobs > 1)
- **Serial Default**: n_jobs=1 to avoid nested parallelism

### 3. Cluster Assignment
- **Sequential Blocks**: Assigns consecutive indices to clusters
- **Even Distribution**: First r clusters get (q+1) samples, rest get q
- **Deterministic**: Same input → same clusters

## Technical Details

### Input
- **y_data**: Shape `(D, N)` - D features, N samples
- **subspace_dim**: Target subspace dimension
- **Nb**: Block size (samples per cluster)
- **n_jobs**: Parallel jobs (1 = serial, -1 = all cores)

### Processing Steps

1. **Compute N_clusters**:
   ```python
   N_clusters = round(N / Nb)
   N_clusters = max(1, N_clusters)
   ```

2. **Single Cluster Case**:
   - If N_clusters <= 1, train one autoencoder on all data
   - Return list with single autoencoder

3. **Block Distribution**:
   - Compute cluster sizes
   - Split indices into clusters
   - Even distribution

4. **Train Autoencoders**:
   - For each cluster, extract subset
   - Train autoencoder on subset
   - Collect into list

### Output
- **AE_arr**: List of autoencoder dictionaries
- **Length**: N_clusters (one per cluster)

## Why It's Used

1. **Cluster-Specific Learning**: Each cluster gets its own representation
2. **Parallel Training**: Speedup via parallelization
3. **Memory Management**: Smaller clusters = less memory per autoencoder
4. **Scalability**: Handles large datasets

## Integration with Project

- **Used By**: `kahm_regression.py` during KAHM training
- **Trains**: Per-output-cluster autoencoders
- **Purpose**: Learn input-space representations for each output cluster

## Key Features

### Uniform Splitting
- **Even Distribution**: Balances cluster sizes
- **Sequential**: Simple, deterministic assignment
- **No Overlap**: Each sample in exactly one cluster

### Parallel Training
- **Optional**: Controlled via n_jobs
- **Default Serial**: Avoids nested parallelism issues
- **Joblib**: Uses joblib.Parallel when enabled

### Memory Efficiency
- **Subset Extraction**: Only loads cluster data
- **Independent Training**: No cross-cluster dependencies
- **Can Save**: Disk-backed training for very large clusters

## Design Decisions

1. **Why Block-Based?**
   - Simple, deterministic
   - Even distribution
   - Fast computation

2. **Why Sequential Assignment?**
   - Deterministic (same input → same clusters)
   - Fast (no distance computation)
   - Works well for clustered data

3. **Why Default Serial?**
   - Avoids nested parallelism
   - More predictable memory usage
   - Easier debugging

## Mathematical Foundation

Given:
- N samples divided into C clusters
- Each cluster has approximately N/C samples

For cluster c with samples I_c:
- Train autoencoder: `AE_c = autoencoder(y_data[:, I_c], subspace_dim)`
- Result: List `[AE_1, AE_2, ..., AE_C]`

## Usage Example

```python
from parallel_autoencoders import parallel_autoencoders

y_data = ...  # (D, N)
subspace_dim = 20
Nb = 100  # ~100 samples per cluster

AE_arr = parallel_autoencoders(
    y_data,
    subspace_dim=subspace_dim,
    Nb=Nb,
    n_jobs=1,  # Serial to avoid nested parallelism
    verbose=True
)
# Returns list of C autoencoders
```

## Performance Characteristics

- **Time**: O(C × N_cluster² × D) - linear in clusters
- **Memory**: O(D × N_cluster) per cluster
- **Parallel Speedup**: Linear in n_jobs (if no contention)
- **Scalability**: Good for C < 1000 (or with disk-backed training)

## Relationship to KAHM

In KAHM training:
1. Cluster outputs (Y) into C clusters
2. For each output cluster, find corresponding input samples (X)
3. Train autoencoder on those input samples
4. Use autoencoder to compute distance from new input to cluster

This script handles step 3 when each cluster has multiple blocks.

