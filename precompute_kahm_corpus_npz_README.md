# precompute_kahm_corpus_npz.py

## Purpose

**Precomputes KAHM embeddings** for the entire corpus. Takes IDF-SVD corpus embeddings, applies the trained KAHM regressor, and saves approximate Mixedbread embeddings. This enables fast retrieval without on-the-fly regression.

## Key Concepts

### 1. Precomputation Strategy
- **Batch Processing**: Process corpus in batches
- **KAHM Regression**: Apply trained regressor to each batch
- **Normalization**: L2-normalize for cosine similarity
- **Efficiency**: Much faster than embedding each query separately

### 2. Output Format
- **NPZ Bundle**: Same format as other embedding indices
- **L2 Normalized**: Ready for FAISS cosine similarity
- **Metadata**: Tracks source files and configuration

### 3. Use Cases
- **Fast Retrieval**: Precomputed index for similarity search
- **Full-KAHM Evaluation**: Compare KAHM corpus vs Mixedbread corpus
- **Production**: Deploy without inference-time regression

## Technical Details

### Input
- **IDF-SVD NPZ**: `embedding_index_idf_svd.npz`
- **KAHM Model**: `kahm_regressor_idf_to_mixedbread.joblib`

### Output
- **KAHM Corpus NPZ**: `embedding_index_kahm_mixedbread_approx.npz`
- **Format**: Matches other embedding indices
- **Metadata**: Source fingerprints, model info

### Processing Steps

1. **Load Inputs**:
   - Load IDF-SVD embeddings
   - Load trained KAHM model
   - Verify dimensions match

2. **Normalize Inputs**:
   - L2-normalize IDF-SVD embeddings
   - Required for cosine similarity

3. **Batch Regression**:
   - Process in batches (e.g., 2048)
   - Apply KAHM regressor
   - Soft or hard mode

4. **Normalize Outputs**:
   - L2-normalize KAHM embeddings
   - Ready for FAISS index

5. **Save NPZ**:
   - Same structure as other indices
   - Include metadata and fingerprints

## Why It's Used

1. **Performance**: Precomputed = faster than on-the-fly
2. **Evaluation**: Enables Full-KAHM vs Mixedbread comparison
3. **Production**: Deployable without inference-time regression
4. **Reproducibility**: Fixed embeddings for consistent evaluation

## Usage Example

```bash
python precompute_kahm_corpus_npz.py \
    --idf_svd_npz embedding_index_idf_svd.npz \
    --kahm_model kahm_regressor_idf_to_mixedbread.joblib \
    --out_npz embedding_index_kahm_mixedbread_approx.npz \
    --kahm_mode soft \
    --batch 2048
```

## Integration with Project

- **Inputs**: IDF-SVD embeddings + trained KAHM model
- **Output**: KAHM corpus embeddings NPZ
- **Feeds**: Evaluation script for Full-KAHM comparison
- **Usage**: Can replace Mixedbread index for retrieval

## Key Features

### Batching
- **Memory Efficient**: Process large corpora in chunks
- **Configurable**: Adjust batch size for memory constraints
- **Progress Tracking**: Optional progress bars

### Normalization
- **Input L2**: Ensures cosine similarity geometry
- **Output L2**: Ready for FAISS cosine search
- **Consistent**: Same normalization as other indices

### Metadata
- **Source Tracking**: Records input files
- **Fingerprints**: Detects input changes
- **Configuration**: Records KAHM mode and settings

## Design Decisions

1. **Why Precompute?**
   - Faster than on-the-fly regression
   - Enables direct corpus comparison
   - Production-ready deployment

2. **Why Batch Processing?**
   - Handles large corpora
   - Controls memory usage
   - Progress tracking

3. **Why Normalize?**
   - Cosine similarity requires unit vectors
   - Matches other embedding indices
   - FAISS inner product = cosine for unit vectors

## Performance Characteristics

- **Speed**: Depends on corpus size and KAHM model complexity
- **Memory**: Batch size determines peak memory
- **Disk**: Output NPZ size = N × D × 4 bytes (float32)
- **Scalability**: Handles millions of sentences

## Output Structure

```python
{
    "sentence_id": (N,) int64,
    "embeddings": (N, D_out) float32,
    "created_at_utc": str,
    "source_idf_svd_npz": str,
    "source_kahm_model": str,
    "kahm_mode": "soft" | "hard",
    "n_sentences": int,
    "d_in": int,
    "d_out": int
}
```

