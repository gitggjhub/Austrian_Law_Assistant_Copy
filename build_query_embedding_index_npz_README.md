# build_query_embedding_index_npz.py

## Purpose

**Precomputes query embeddings** for the QUERY_SET using Mixedbread SentenceTransformer. Saves embeddings to NPZ for use in training and evaluation without requiring torch dependencies.

## Key Concepts

### 1. Query Precomputation
- **Avoid Torch**: Separate process from training
- **Precompute Once**: Reuse across multiple training runs
- **Same Model**: Uses same Mixedbread model as corpus embeddings

### 2. Query Prefix
- **Default**: "query: " prefix
- **Model-Specific**: Some models benefit from query prefix
- **Configurable**: Can be changed via CLI

### 3. L2 Normalization
- **Default Enabled**: Normalizes embeddings
- **Cosine Similarity**: Required for FAISS cosine search
- **Consistent**: Same normalization as corpus embeddings

## Technical Details

### Input
- **Query Set**: `query_set.py` with `TRAIN_QUERY_SET` or `TEST_QUERY_SET`
- **Model**: Mixedbread SentenceTransformer model
- **Device**: CPU/CUDA/MPS (auto-detection)

### Output
- **NPZ File**: `queries_embedding_index.npz` (default)
- **Contents**:
  - `query_id`: Array of query IDs
  - `query_text`: Array of query texts
  - `embeddings`: (Q, D) embedding matrix
  - Metadata: Model, device, normalization info

### Processing Steps

1. **Load Query Set**:
   - Import from `query_set.py`
   - Validate query fields
   - Extract IDs and texts

2. **Load Model**:
   - SentenceTransformer with specified model
   - Truncate to specified dimension
   - Move to specified device

3. **Encode Queries**:
   - Add query prefix
   - Batch encoding
   - Normalize embeddings

4. **Save NPZ**:
   - Atomic write
   - Include metadata
   - Compressed by default

## Why It's Used

1. **Training**: Include queries in KAHM training without torch
2. **Evaluation**: Precomputed queries for evaluation
3. **Separation**: Keeps training process torch-free
4. **Reproducibility**: Fixed embeddings for consistent evaluation

## Usage Example

```bash
python build_query_embedding_index_npz.py \
    --out queries_embedding_index.npz \
    --model mixedbread-ai/deepset-mxbai-embed-de-large-v1 \
    --device cuda \
    --batch 64 \
    --normalize
```

## Integration with Project

- **Used By**: `train_kahm_embedding_regressor.py` (if enabled)
- **Feeds**: Training and evaluation scripts
- **Purpose**: Precompute query embeddings once

## Key Features

### Torch-Free Training
- **Separate Process**: Run before training
- **No Dependencies**: Training doesn't need torch
- **OpenMP**: Avoids OpenMP conflicts

### Streaming Support
- **Large Query Sets**: Can process in chunks
- **Memory Efficient**: Reduces peak RAM
- **Progress Tracking**: Optional progress bars

### Metadata
- **Tracking**: Records model, device, settings
- **Reproducibility**: Includes query prefix and normalization
- **Verification**: Can verify against query set

## Design Decisions

1. **Why Precompute?**
   - Avoid torch in training process
   - Faster training (no on-the-fly embedding)
   - Reproducibility

2. **Why Query Prefix?**
   - Some models benefit from explicit prefix
   - Distinguishes queries from documents
   - Matches corpus embedding format

3. **Why NPZ Format?**
   - Fast I/O with NumPy
   - Same format as other indices
   - Easy to load in training

## Output Structure

```python
{
    "query_id": (Q,) str,
    "query_text": (Q,) str,
    "embeddings": (Q, D) float32,
    "created_at_utc": str,
    "model": str,
    "device": str,
    "dim": int,
    "query_prefix": str,
    "normalized": bool
}
```

