# build_embedding_index_npz.py

## Purpose

Builds a **semantic embedding index** using the Mixedbread SentenceTransformer model. This creates high-quality embeddings for the entire corpus, serving as the **target space** for KAHM regression.

## Key Concepts

### 1. SentenceTransformer Embeddings
- **Model**: `mixedbread-ai/deepset-mxbai-embed-de-large-v1`
- **Type**: BERT-based transformer fine-tuned for German
- **Quality**: State-of-the-art semantic embeddings
- **Cost**: Expensive (requires GPU for speed)

### 2. Embedding Index Structure
- **Format**: NPZ (NumPy compressed archive)
- **Contents**:
  - `sentence_id`: Array of IDs (aligned with corpus)
  - `embeddings`: 2D array (N sentences × D dimensions)
  - Metadata: Model name, fingerprint, creation time

### 3. Batching & Memory Management
- **CUDA batching**: Efficient GPU utilization
- **Streaming mode**: Reduces peak RAM for large corpora
- **OOM handling**: Automatic batch size reduction
- **Progress tracking**: Optional progress bars

## Technical Details

### Input
- **Corpus**: `ris_sentences.parquet` (default)
- **Required columns**: `sentence_id`, `sentence`
- **Format**: Pandas DataFrame from Parquet

### Output
- **File**: `embedding_index.npz` (default)
- **Embeddings**: Float32 arrays
- **Normalization**: Optional L2 normalization
- **Compression**: Compressed NPZ by default

### Processing Steps

1. **Load Corpus**: Read Parquet file
2. **Compute Fingerprint**: SHA256 hash for integrity checking
3. **Load Model**: SentenceTransformer on specified device
4. **Encode Sentences**: Batch encoding with progress
5. **Save NPZ**: Atomic write with verification

### Device Selection
- **auto**: Detects best available (CUDA > MPS > CPU)
- **cuda**: NVIDIA GPU
- **mps**: Apple Silicon GPU
- **cpu**: CPU fallback

## Why It's Used

1. **Reference Embeddings**: Gold standard for semantic quality
2. **Target Space**: KAHM learns to approximate this space
3. **Evaluation Baseline**: Compares KAHM against Mixedbread
4. **Query Embeddings**: Can embed queries for retrieval

## Usage Example

```bash
python build_embedding_index_npz.py \
    --corpus ris_sentences.parquet \
    --out embedding_index.npz \
    --model mixedbread-ai/deepset-mxbai-embed-de-large-v1 \
    --device cuda \
    --batch-size 64 \
    --normalize \
    --compress
```

## Integration with Project

- **Feeds**: Evaluation script, KAHM training
- **Comparison**: Baseline for retrieval quality
- **Queries**: Can embed queries for semantic search
- **Target**: KAHM regressor maps to this space

## Key Features

### Memory Optimization
- **Streaming**: Process in chunks to reduce peak RAM
- **OOM Recovery**: Automatically reduces batch size
- **Garbage Collection**: Releases model after encoding

### Reliability
- **Atomic Writes**: Prevents corruption on interruption
- **Fingerprinting**: Detects corpus changes
- **Verification**: Checks output integrity

### Flexibility
- **Device Selection**: Works on CPU/GPU
- **Normalization**: Optional L2 normalization
- **Truncation**: Optional dimension truncation

## Design Decisions

1. **Why SentenceTransformer?**
   - Best semantic quality for German
   - Widely used and proven
   - Good balance of quality and speed

2. **Why NPZ format?**
   - Fast I/O with NumPy
   - Preserves array types
   - Compressed for storage efficiency

3. **Why atomic writes?**
   - Prevents partial/corrupted files
   - Safe for long-running jobs
   - Enables resume on failure

## Performance Considerations

- **GPU Recommended**: 10-100x faster than CPU
- **Batch Size**: Larger = faster, but more memory
- **Streaming**: Use for corpora > 100k sentences
- **Normalization**: Minimal cost, enables cosine similarity

