# otfl_blocksafe.py

## Purpose

**Safety patches for OTFL (Optimized Transfer Function Learning)** to handle degenerate cases that cause crashes. Specifically handles:
1. Degenerate PCA (all eigenvalues ≈ 0)
2. Singleton blocks (N < 2 samples)
3. Numerical instability

## Key Concepts

### 1. Degenerate PCA Handling
- **Problem**: When all eigenvalues ≈ 0, PCA fails
- **Solution**: Inject jitter (small noise) and retry
- **Fallback**: Trivial reduction if jitter fails

### 2. Singleton Block Handling
- **Problem**: Autoencoder needs N ≥ 2 samples
- **Solution**: Duplicate sample with jitter to get N=2
- **Preserves Geometry**: Jitter is small relative to data scale

### 3. Adaptive Jitter
- **Initial Scale**: Based on machine epsilon or fixed value
- **Exponential Growth**: Increase jitter if first attempt fails
- **L2 Normalization**: Optionally normalize after jitter

## Technical Details

### Monkey Patching
- **Targets**: `dim_reduce.dim_reduce`, `autoencoder.autoencoder`
- **Method**: Replaces functions at runtime
- **Backend**: Requires threading (not loky) on macOS

### Patched Functions

#### dim_reduce_safe()
- **Wraps**: Original `dim_reduce()`
- **Handles**: "No eigenvalues > eps" ValueError
- **Strategy**: 
  1. Try original function
  2. If fails, inject jitter and retry (up to jitter_tries)
  3. If still fails, return trivial reduction

#### autoencoder_safe()
- **Wraps**: Original `autoencoder()`
- **Handles**: N < 2 samples
- **Strategy**: Duplicate sample with jitter to get N=2

### Jitter Strategy
```python
noise = rng.normal(0, std, size=y.shape)
y2 = y + noise
if l2_normalized:
    y2 = l2_normalize(y2)
```

## Why It's Used

1. **Robustness**: Prevents training failures
2. **Edge Cases**: Handles degenerate clusters
3. **Production**: Required for large-scale training
4. **Reproducibility**: Controlled random seed

## Integration with Project

- **Enabled By**: `train_kahm_embedding_regressor.py` (default)
- **Patches**: OTFL modules before training
- **Context Manager**: Used with joblib backend

## Key Features

### Controlled Randomness
- **Random Seed**: Configurable for reproducibility
- **Log Budget**: Limits verbose output
- **Deterministic**: Same input + seed → same jitter

### L2 Normalization
- **Optional**: Can preserve unit-norm structure
- **Geometric**: Maintains embedding geometry
- **Important**: For unit-norm embeddings

### Statistics Tracking
- **Counters**: Tracks repair attempts
- **Debugging**: Helps identify problematic clusters
- **Reporting**: Included in model metadata

## Usage Example

```python
from otfl_blocksafe import enable_otfl_blocksafe

ctx_factory = enable_otfl_blocksafe(
    jitter_std=1e-5,
    jitter_tries=6,
    backend="threading",
    l2_normalized=True,
    random_seed=0
)

with ctx_factory():
    # Training code that uses dim_reduce/autoencoder
    model = train_kahm_regressor(...)
```

## Design Decisions

1. **Why Jitter?**
   - Breaks degeneracy without changing data much
   - Preserves local structure
   - Random prevents systematic bias

2. **Why Exponential Growth?**
   - Start small (preserve structure)
   - Increase if needed (more aggressive repair)
   - Balance: Structure vs robustness

3. **Why Trivial Fallback?**
   - Better than crashing
   - Guaranteed to work
   - Last resort option

4. **Why Threading Backend?**
   - Monkey patches don't propagate to subprocesses
   - macOS compatibility
   - Avoids OpenMP conflicts

## When It Activates

- **PCA Degeneracy**: When covariance matrix is rank-deficient
- **Small Clusters**: When cluster has N < 2 samples after subsampling
- **Numerical Issues**: Near-zero eigenvalues due to numerical precision

## Statistics Tracked

- **dimreduce_hits**: Times PCA degeneracy detected
- **dimreduce_repaired**: Times jitter successfully repaired
- **dimreduce_fallbacks**: Times trivial reduction used
- **autoencoder_singletons_augmented**: Times singleton blocks fixed

## Performance Impact

- **Minimal**: Only activates on edge cases
- **Jitter Overhead**: Small (just noise addition)
- **Retries**: At most jitter_tries attempts
- **Overall**: Negligible for normal cases

