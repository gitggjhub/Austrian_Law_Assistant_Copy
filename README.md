prompt::: understand the whole project and explain me each python file and its technical content for each file create a readme file and explain the concepts and why it is used in the project, I need deep explanation and the flow among the project and files

# Austrian Law Assistant Project

## Overview

This project implements a **KAHM (Kernel-based Autoencoder with Hierarchical Mapping)** embedding system for semantic retrieval in Austrian legal documents. The system processes German legal PDFs, extracts sentences, creates multiple embedding representations, and uses kernel-based regression to map between embedding spaces for efficient retrieval.

## Core Architecture

The project follows a **multi-stage pipeline**:

1. **PDF Processing** → Extract sentences from legal PDFs
2. **Embedding Generation** → Create multiple embedding representations (IDF-SVD, Mixedbread, KAHM)
3. **KAHM Regression Training** → Train a regressor to map IDF-SVD → Mixedbread space
4. **Corpus Precomputation** → Precompute KAHM embeddings for entire corpus
5. **Evaluation** → Compare retrieval performance across embedding methods

## Project Flow

```
PDFs (ris_pdfs/)
    ↓
extract_sentences_from_German_pdfs.py
    ↓
ris_sentences.parquet
    ↓
    ├─→ build_embedding_index_npz.py → embedding_index.npz (Mixedbread embeddings)
    ├─→ build_embedding_index_idf_svd_npz.py → embedding_index_idf_svd.npz (IDF-SVD embeddings)
    └─→ build_query_embedding_index_npz.py → queries_embedding_index.npz (Query embeddings)
    ↓
train_kahm_embedding_regressor.py
    ↓
kahm_regressor_idf_to_mixedbread.joblib
    ↓
precompute_kahm_corpus_npz.py
    ↓
embedding_index_kahm_mixedbread_approx.npz
    ↓
evaluate_three_embeddings.py → Evaluation Report
```

## Key Technologies

- **Sentence Transformers**: Mixedbread model for semantic embeddings
- **TF-IDF + SVD**: Classical information retrieval embeddings
- **KAHM Regression**: Kernel-based mapping between embedding spaces
- **OTFL (Optimized Transfer Function Learning)**: Autoencoder-based clustering
- **FAISS**: Fast similarity search for retrieval

## Main Concepts

### 1. Embedding Spaces

- **IDF-SVD**: Fast, classical IR embeddings (TF-IDF + TruncatedSVD)
- **Mixedbread**: State-of-the-art semantic embeddings (SentenceTransformers)
- **KAHM**: Approximated Mixedbread embeddings via regression from IDF-SVD

### 2. KAHM Method

KAHM (Kernel-based Autoencoder with Hierarchical Mapping) uses:

- **Output Clustering**: K-means clustering of target embeddings
- **Per-cluster Autoencoders**: Learn subspace representations
- **Kernel Regression**: Map input embeddings to target space
- **Distance-based Probability**: Soft assignment to clusters

### 3. Retrieval Pipeline

1. Query embedding (IDF-SVD or Mixedbread)
2. If using KAHM: regress query embedding to Mixedbread space
3. FAISS search in appropriate corpus embedding index
4. Return top-k most similar sentences

## File Organization

### Data Processing

- `extract_sentences_from_German_pdfs.py`: PDF → sentences pipeline
- `query_set.py`: Query definitions and ground truth

### Embedding Building

- `build_embedding_index_npz.py`: Mixedbread embeddings
- `build_embedding_index_idf_svd_npz.py`: IDF-SVD embeddings
- `build_query_embedding_index_npz.py`: Precompute query embeddings

### KAHM Core

- `train_kahm_embedding_regressor.py`: Train KAHM regressor
- `precompute_kahm_corpus_npz.py`: Precompute corpus KAHM embeddings
- `kahm_regression.py`: Core KAHM regression implementation

### KAHM Utilities (OTFL)

- `autoencoder.py`: Basic autoencoder implementation
- `autoencoder_filtering_extended.py`: Autoencoder-based distance computation
- `parallel_autoencoders.py`: Train multiple autoencoders in parallel
- `combine_multiple_autoencoders_extended.py`: Combine multiple autoencoder distances
- `dim_reduce.py`: Dimensionality reduction (PCA-based)
- `kxx_matrix.py`: Kernel matrix computation (training)
- `kxa_matrix.py`: Kernel matrix computation (inference)
- `kernel_regularized_least_squares.py`: Kernel regression solver
- `distance_matrix.py`: Euclidean distance matrix computation
- `otfl_blocksafe.py`: Safety patches for degenerate cases

### Evaluation

- `evaluate_three_embeddings.py`: Comprehensive evaluation script

### Pipeline

- `run_pipeline_defaults.py`: Run entire pipeline end-to-end

## Usage

See individual README files for each module, or run:

```bash
python run_pipeline_defaults.py
```

This executes the full pipeline with default settings.

## Dependencies

- NumPy, Pandas, scikit-learn
- SentenceTransformers (Hugging Face)
- PyMuPDF or pdfplumber (PDF extraction)
- FAISS (similarity search)
- Joblib (model serialization)
- PyArrow (Parquet files)

## Research Context

This project implements KAHM as a **low-cost alternative** to expensive semantic embeddings:

- **Baseline**: IDF-SVD (fast, classical IR)
- **Target**: Mixedbread (expensive, state-of-the-art)
- **Proposed**: KAHM (fast approximation of Mixedbread quality)

The evaluation compares retrieval quality, showing KAHM achieves near-Mixedbread performance at IDF-SVD computational cost.
