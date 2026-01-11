# kahm_regression.py

## Purpose

**Core KAHM implementation**: Kernel-based regression via output clustering. Maps embeddings from one space (e.g., IDF-SVD) to another (e.g., Mixedbread) using autoencoder-based clustering.

## Key Concepts

### 1. KAHM Architecture
```
Input Embeddings (IDF-SVD)
    ↓
K-means Clustering (on Output Space)
    ↓
Per-Cluster Autoencoders (on Input Space)
    ↓
Kernel Regression (distance → probability)
    ↓
Output Embeddings (Mixedbread)
```

### 2. Training Process

1. **Output Clustering**: 
   - K-means on target embeddings (Y)
   - Creates C clusters (e.g., 20,000)
   - Each cluster represents a region in target space

2. **Input Clustering**:
   - For each output cluster, find corresponding input samples
   - Train autoencoder on those input samples
   - Learn subspace representation

3. **Distance Computation**:
   - For new input, compute distance to each cluster
   - Using autoencoder reconstruction error
   - Distance measures how well input fits each cluster

4. **Soft Prediction**:
   - Convert distances to probabilities
   - Weighted combination of cluster centers
   - Output = Σ (probability × cluster_center)

### 3. Hard vs Soft Mode

- **Hard Mode**: 
  - Assign to nearest cluster (min distance)
  - Output = center of nearest cluster
  - Fast, deterministic

- **Soft Mode**:
  - Weighted combination of top-k clusters
  - Probabilities: `(1 - distance)^alpha`
  - More accurate, smoother predictions

## Technical Details

### Input/Output Format
- **X**: Input embeddings `(D_in, N)` - columns are samples
- **Y**: Target embeddings `(D_out, N)` - columns are samples
- **Output**: Regressed embeddings `(D_out, N_new)`

### Clustering
- **Algorithm**: K-means or MiniBatchKMeans (for large C)
- **Singleton Handling**: Merge singletons into nearest cluster
- **Empty Cluster Removal**: Remap to contiguous labels

### Autoencoder Training
- **Per Cluster**: One autoencoder per output cluster
- **Subspace Dimension**: Typically 20-50 dimensions
- **Parallel Training**: Multiple clusters trained in parallel
- **Memory**: Can save to disk for large C

### Distance Computation
- **Folding Distance**: Combines reconstruction error + cosine distance
- **Normalized**: Distances in [0, 1] range
- **Efficient**: Vectorized computation

### Probability Mapping
```
S = (1 - D)^alpha        # Sharpened scores
Keep top-k only          # Truncation
P = S / sum(S)           # Normalize to probabilities
```

## Why It's Used

1. **Efficient Mapping**: Fast approximation of expensive embeddings
2. **Nonlinear**: Captures complex relationships via clustering
3. **Scalable**: Handles large vocabularies and corpora
4. **Interpretable**: Cluster structure reveals embedding organization

## Usage Example

### Training
```python
from kahm_regression import train_kahm_regressor

model = train_kahm_regressor(
    X=X_train,           # (D_in, N)
    Y=Y_train,           # (D_out, N)
    n_clusters=20000,
    subspace_dim=20,
    Nb=100,
    random_state=0
)
```

### Inference
```python
from kahm_regression import kahm_regress

Y_pred = kahm_regress(
    model, 
    X_new,              # (D_in, N_new)
    mode="soft",        # or "hard"
    batch_size=1024
)
```

## Integration with Project

- **Training**: `train_kahm_embedding_regressor.py` uses this
- **Inference**: `precompute_kahm_corpus_npz.py` uses this
- **Core Logic**: All KAHM operations depend on this module

## Key Features

### Memory Optimization
- **Disk-Backed**: Save autoencoders to disk (for C > 1000)
- **Batching**: Process large inputs in chunks
- **Lazy Loading**: Load autoencoders on demand

### Scalability
- **Large C**: Handles 10k+ clusters
- **MiniBatch K-means**: Faster clustering for large C
- **Subsampling**: Limit training samples per cluster

### Tuning
- **Soft Parameters**: Tune alpha and topk on validation set
- **Grid Search**: Automatic hyperparameter tuning
- **MSE Objective**: Optimizes embedding quality

## Design Decisions

1. **Why Output Clustering?**
   - Target space is fixed (Mixedbread)
   - Discover structure in target space
   - One-to-many mapping (many inputs → one cluster)

2. **Why Autoencoders?**
   - Learn manifold structure in input space
   - Subspace representation is efficient
   - Captures nonlinear relationships

3. **Why Soft Prediction?**
   - Hard mode is too coarse
   - Soft allows interpolation
   - Better reconstruction quality

4. **Why Distance-Based Probability?**
   - Intuitive: closer = more likely
   - Flexible: alpha controls sharpness
   - Efficient: vectorized computation

## Mathematical Foundation

KAHM learns a mapping f: X → Y where:
- Y is partitioned into C clusters
- Each cluster has center μ_c
- Each cluster has autoencoder AE_c: X → subspace

Prediction:
```
d_c = distance(x, AE_c)        # Distance to cluster c
p_c = probability(d_c)          # Soft assignment
y_hat = Σ p_c × μ_c            # Weighted combination
```

## Performance Characteristics

- **Training**: O(N × D × C) - depends on corpus and clusters
- **Inference**: O(C × N_new × D_in) - linear in clusters
- **Memory**: O(C × D_subspace × D_in) - per-cluster autoencoders
- **Quality**: Near-Mixedbread quality at IDF-SVD speed

## Output Model Structure

```python
{
    "classifier": [AE_1, AE_2, ..., AE_C],  # Autoencoders
    "cluster_centers": (D_out, C),          # Target cluster centers
    "n_clusters": C,                        # Number of clusters
    "input_scale": float,                   # Input scaling factor
    "soft_alpha": float,                    # Tuned alpha
    "soft_topk": int,                       # Tuned topk
    "classifier_dir": str,                  # Path to disk-backed AEs
    "model_id": str                         # Model identifier
}
```

