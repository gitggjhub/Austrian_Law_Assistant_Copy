# Documentation Index

This project contains comprehensive README files for each Python module. This index helps you navigate the documentation.

## Main Documentation

- **[README.md](README.md)**: Project overview, architecture, and high-level flow

## Data Processing

1. **[extract_sentences_from_German_pdfs_README.md](extract_sentences_from_German_pdfs_README.md)**
   - PDF → sentence extraction
   - Legal text normalization
   - Entry point of pipeline

## Embedding Building

2. **[build_embedding_index_npz_README.md](build_embedding_index_npz_README.md)**
   - Mixedbread semantic embeddings
   - Target space for KAHM regression

3. **[build_embedding_index_idf_svd_npz_README.md](build_embedding_index_idf_svd_npz_README.md)**
   - IDF-SVD classical IR embeddings
   - Input space for KAHM regression

4. **[build_query_embedding_index_npz_README.md](build_query_embedding_index_npz_README.md)**
   - Precompute query embeddings
   - Avoids torch in training

## KAHM Core

5. **[kahm_regression_README.md](kahm_regression_README.md)**
   - Core KAHM implementation
   - Kernel-based regression via clustering

6. **[train_kahm_embedding_regressor_README.md](train_kahm_embedding_regressor_README.md)**
   - Training script for KAHM regressor
   - Handles embedding alignment and query augmentation

7. **[precompute_kahm_corpus_npz_README.md](precompute_kahm_corpus_npz_README.md)**
   - Precompute KAHM embeddings for corpus
   - Enables fast retrieval

## KAHM Utilities (OTFL)

8. **[autoencoder_README.md](autoencoder_README.md)**
   - Basic autoencoder implementation
   - PCA + kernel regression

9. **[parallel_autoencoders_README.md](parallel_autoencoders_README.md)**
   - Train multiple autoencoders in parallel
   - Block-based clustering

10. **[autoencoder_filtering_extended_README.md](autoencoder_filtering_extended_README.md)**
    - Inference with trained autoencoder
    - Distance computation

11. **[combine_multiple_autoencoders_extended_README.md](combine_multiple_autoencoders_extended_README.md)**
    - Combine distances from multiple autoencoders
    - Minimum distance strategy

12. **[dim_reduce_README.md](dim_reduce_README.md)**
    - PCA dimensionality reduction
    - Building block for autoencoders

13. **[kxx_matrix_README.md](kxx_matrix_README.md)**
    - Kernel matrix for training (Gram matrix)
    - Pairwise similarities

14. **[kxa_matrix_README.md](kxa_matrix_README.md)**
    - Kernel matrix for inference (cross-kernel)
    - Query-to-training similarities

15. **[kernel_regularized_least_squares_README.md](kernel_regularized_least_squares_README.md)**
    - Kernel regression solver
    - Regularized least squares

16. **[distance_matrix_README.md](distance_matrix_README.md)**
    - Squared Euclidean distance computation
    - Vectorized implementation

17. **[otfl_blocksafe_README.md](otfl_blocksafe_README.md)**
    - Safety patches for OTFL
    - Handles degenerate cases

## Evaluation

18. **[evaluate_three_embeddings_README.md](evaluate_three_embeddings_README.md)**
    - Comprehensive evaluation script
    - Comparison of embedding methods
    - Publication-ready reports

## Pipeline

19. **[run_pipeline_defaults_README.md](run_pipeline_defaults_README.md)**
    - End-to-end pipeline runner
    - Executes all stages sequentially

## Utilities

20. **[idf_svd_components_README.md](idf_svd_components_README.md)**
    - Auto-generated scikit-learn components
    - Portable joblib serialization

## Project Flow Summary

```
PDFs
  ↓
[1] extract_sentences_from_German_pdfs.py
  ↓
ris_sentences.parquet
  ↓
    ├─→ [2] build_embedding_index_npz.py (Mixedbread)
    ├─→ [3] build_embedding_index_idf_svd_npz.py (IDF-SVD)
    └─→ [4] build_query_embedding_index_npz.py (Queries)
  ↓
[6] train_kahm_embedding_regressor.py
    Uses: [5] kahm_regression.py
    Uses: [8-17] OTFL utilities
  ↓
kahm_regressor.joblib
  ↓
[7] precompute_kahm_corpus_npz.py
  ↓
KAHM corpus embeddings
  ↓
[18] evaluate_three_embeddings.py
  ↓
Evaluation Report
```

## Quick Start

1. Read **[README.md](README.md)** for overview
2. Read **[extract_sentences_from_German_pdfs_README.md](extract_sentences_from_German_pdfs_README.md)** for data processing
3. Read **[kahm_regression_README.md](kahm_regression_README.md)** for core KAHM concept
4. Read **[run_pipeline_defaults_README.md](run_pipeline_defaults_README.md)** to run full pipeline
5. Read **[evaluate_three_embeddings_README.md](evaluate_three_embeddings_README.md)** for evaluation

## Concepts by Category

### Embedding Spaces
- Mixedbread: Semantic embeddings (target)
- IDF-SVD: Classical IR embeddings (input)
- KAHM: Approximated Mixedbread (proposed)

### KAHM Architecture
- Output clustering (K-means on target space)
- Per-cluster autoencoders (input space representation)
- Kernel regression (distance → probability)
- Weighted combination (cluster centers)

### Key Algorithms
- PCA (dimensionality reduction)
- K-means (clustering)
- Kernel regression (mapping)
- FAISS (similarity search)

### Evaluation Metrics
- Hit@k (does correct law appear in top-k?)
- MRR@k (mean reciprocal rank)
- Majority accuracy (vote-based routing)
- Cosine alignment (embedding-space similarity)

