# train_kahm_embedding_regressor.py

## Purpose

**Training script** for KAHM regressor. Loads corpus embeddings (IDF-SVD and Mixedbread), aligns them, optionally includes query embeddings, trains the regressor, and saves the model.

## Key Concepts

### 1. Embedding Alignment
- **Sentence ID Matching**: Aligns embeddings by `sentence_id`
- **Common Subset**: Only uses sentences present in both embeddings
- **Shape Verification**: Ensures consistent dimensions

### 2. Query Augmentation
- **Optional**: Can include query embeddings in training
- **Source**: Precomputed query embeddings NPZ
- **Purpose**: Improves mapping for query-like inputs

### 3. Train/Validation/Test Split
- **Training**: Core sentence embeddings (+ queries)
- **Validation**: Used for soft parameter tuning
- **Test**: Final evaluation (or validation if no test split)

### 4. BlockSafe Integration
- **Degenerate Handling**: Patches OTFL for edge cases
- **Threading Backend**: Prevents OpenMP conflicts
- **Jitter Injection**: Handles singular covariance matrices

## Technical Details

### Input Files
- **IDF-SVD NPZ**: `embedding_index_idf_svd.npz`
- **Mixedbread NPZ**: `embedding_index.npz`
- **IDF-SVD Model**: `idf_svd_model.joblib` (for query embedding)
- **Query NPZ** (optional): `queries_embedding_index.npz`

### Output
- **KAHM Model**: `kahm_regressor_idf_to_mixedbread.joblib`
- **Autoencoder Cache**: `kahm_ae_cache/kahm_<model_id>/`

### Processing Pipeline

1. **Load Embeddings**: 
   - Load both NPZ files
   - Extract sentence IDs and embeddings
   - Align by common IDs

2. **Query Embedding** (if enabled):
   - Load/embed queries with IDF-SVD
   - Load precomputed Mixedbread query embeddings
   - Concatenate to training set

3. **Train/Test Split**:
   - Split corpus embeddings
   - Optional validation split for tuning

4. **Normalization**:
   - L2-normalize all embeddings
   - Critical for cosine similarity

5. **Enable BlockSafe** (if requested):
   - Monkey-patch OTFL modules
   - Handle degenerate cases

6. **Train KAHM**:
   - Call `train_kahm_regressor()`
   - Save autoencoders to disk
   - Return model dict

7. **Tune Soft Parameters** (optional):
   - Grid search over alpha, topk
   - Optimize on validation set
   - Store best parameters in model

8. **Evaluate**:
   - Predict on test/validation set
   - Compute MSE, R², cosine similarity
   - Report metrics

9. **Save Model**:
   - Include metadata
   - Save to joblib file
   - Record fingerprints

## Why It's Used

1. **Central Training**: Single script for all training logic
2. **Reproducibility**: Records all hyperparameters
3. **Evaluation**: Built-in metrics and validation
4. **Flexibility**: Configurable via CLI arguments

## Usage Example

```bash
python train_kahm_embedding_regressor.py \
    --idf_svd_npz embedding_index_idf_svd.npz \
    --semantic_npz embedding_index.npz \
    --idf_svd_model idf_svd_model.joblib \
    --include_queries \
    --queries_npz queries_embedding_index.npz \
    --out kahm_regressor_idf_to_mixedbread.joblib \
    --n_clusters 20000 \
    --subspace_dim 20 \
    --tune_soft \
    --blocksafe
```

## Integration with Project

- **Inputs**: Embedding indices from previous stages
- **Output**: Trained KAHM model
- **Feeds**: Precomputation and evaluation scripts
- **Dependencies**: Uses `kahm_regression.py` core logic

## Key Features

### Memory Management
- **Early Deletion**: Frees large arrays after alignment
- **In-place Normalization**: Reduces memory copies
- **Disk-Backed Classifiers**: Saves autoencoders to disk

### Query Augmentation
- **Precomputed**: Preferred (no torch dependency)
- **On-the-fly**: Fallback if NPZ missing
- **L2 Normalized**: Ensures consistent geometry

### Evaluation Metrics
- **MSE**: Mean squared error
- **R²**: Coefficient of determination
- **Cosine Similarity**: Angular similarity (percentiles)

### BlockSafe
- **Automatic**: Enabled by default
- **Robustness**: Handles degenerate clusters
- **Threading**: Prevents OpenMP conflicts

## Design Decisions

1. **Why Separate Train/Test?**
   - Evaluate generalization
   - Prevent overfitting
   - Report realistic metrics

2. **Why Query Augmentation?**
   - Queries have different distribution
   - Improves query → corpus mapping
   - Better retrieval performance

3. **Why Validation Split?**
   - Tune soft parameters
   - Separate from test set
   - Avoid overfitting to test

4. **Why BlockSafe?**
   - OTFL can crash on edge cases
   - Prevents training failures
   - Improves robustness

## Hyperparameters

### Clustering
- **n_clusters**: 20,000 (typical)
- **kmeans_kind**: auto/full/minibatch
- **random_state**: For reproducibility

### Autoencoders
- **subspace_dim**: 20 (typical)
- **Nb**: 100 (block size)
- **max_train_per_cluster**: Limit samples per cluster

### Soft Mode
- **alpha**: 2-50 (tuning range)
- **topk**: 2-50 (tuning range)
- **tune_soft**: Enable parameter tuning

### Memory
- **model_dtype**: float32 (reduces RAM)
- **save_ae_to_disk**: True (required for large C)
- **preload_eval_classifier**: Optional (speeds up eval)

## Output Model Structure

The saved model includes:
- **Classifier**: Autoencoder list (or disk paths)
- **Cluster Centers**: Target embedding centroids
- **Metadata**: Training configuration, metrics, fingerprints
- **Soft Parameters**: Tuned alpha and topk (if enabled)

## Performance Considerations

- **Training Time**: Hours for large corpora (20k clusters)
- **Memory**: Peak usage during clustering and autoencoder training
- **Disk**: Autoencoder cache can be large (100MB - 10GB)
- **CPU**: Multi-threaded where possible (BlockSafe uses threading)

