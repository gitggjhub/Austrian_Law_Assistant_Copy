# evaluate_three_embeddings.py

## Purpose

**Comprehensive evaluation script** comparing three embedding methods for retrieval: Mixedbread (baseline), IDF-SVD (low-cost baseline), and KAHM (proposed method). Generates publication-ready evaluation reports.

## Key Concepts

### 1. Three Embedding Methods

1. **Mixedbread (True)**:
   - Gold standard semantic embeddings
   - Query: Mixedbread → Corpus: Mixedbread
   - Highest quality, expensive

2. **IDF-SVD**:
   - Classical IR embeddings
   - Query: IDF-SVD → Corpus: IDF-SVD
   - Fast, lower quality baseline

3. **KAHM(query→MB corpus)**:
   - Proposed method
   - Query: IDF-SVD → KAHM regression → Corpus: Mixedbread
   - Fast query embedding, high-quality corpus

4. **Full-KAHM**:
   - End-to-end KAHM
   - Query: IDF-SVD → KAHM regression → Corpus: KAHM (precomputed)
   - Complete KAHM pipeline

### 2. Evaluation Metrics

- **Hit@k**: Does consensus law appear in top-k?
- **MRR@k**: Mean reciprocal rank (unique laws)
- **Top-1 Accuracy**: Is top-ranked law correct?
- **Majority Accuracy**: Majority vote with predominance threshold
- **Consensus Fraction**: Fraction of top-k belonging to consensus law
- **Lift vs Prior**: Improvement over marginal probability

### 3. Statistical Analysis

- **Paired Bootstrap**: Nonparametric confidence intervals
- **Paired Deltas**: Per-query differences
- **Three Storylines**:
  - A: KAHM beats IDF-SVD
  - B: KAHM competitive with Mixedbread
  - C: KAHM aligned with Mixedbread (geometry + neighborhoods)

### 4. Majority-Vote Diagnostics

- **Vote Distribution**: Top-law fraction, margin, entropy
- **Routing Thresholds**: Coverage vs accuracy trade-offs
- **Decomposition**: Coverage vs precision contributions

## Technical Details

### Input Files
- **Corpus Parquet**: `ris_sentences.parquet` (for law_type labels)
- **Mixedbread NPZ**: `embedding_index.npz`
- **IDF-SVD NPZ**: `embedding_index_idf_svd.npz`
- **KAHM Corpus NPZ**: `embedding_index_kahm_mixedbread_approx.npz`
- **IDF-SVD Model**: `idf_svd_model.joblib`
- **KAHM Model**: `kahm_regressor_idf_to_mixedbread.joblib`
- **Query Set**: `query_set.py` with TEST_QUERY_SET

### Processing Pipeline

1. **Load Data**:
   - Load all embedding indices
   - Load corpus with law_type labels
   - Load query set

2. **Align Embeddings**:
   - Find common sentence_ids
   - Subset all indices to common set
   - Extract law_type labels

3. **Embed Queries**:
   - IDF-SVD: Via pipeline
   - KAHM: IDF-SVD → regression
   - Mixedbread: Direct embedding

4. **Build FAISS Indices**:
   - L2-normalized embeddings
   - Inner product = cosine similarity
   - Build index for each corpus

5. **Retrieve**:
   - Search each query against each index
   - Return top-k nearest neighbors
   - Map to law_type labels

6. **Compute Metrics**:
   - Per-query metrics
   - Bootstrap confidence intervals
   - Paired deltas

7. **Generate Report**:
   - Markdown report with tables
   - Three storylines
   - Publication-ready format

## Why It's Used

1. **Validation**: Proves KAHM effectiveness
2. **Comparison**: Systematic comparison of methods
3. **Publication**: Ready-to-use evaluation results
4. **Reproducibility**: Complete evaluation protocol

## Usage Example

```bash
python evaluate_three_embeddings.py \
    --corpus_parquet ris_sentences.parquet \
    --semantic_npz embedding_index.npz \
    --idf_svd_npz embedding_index_idf_svd.npz \
    --kahm_corpus_npz embedding_index_kahm_mixedbread_approx.npz \
    --idf_svd_model idf_svd_model.joblib \
    --kahm_model kahm_regressor_idf_to_mixedbread.joblib \
    --k 10 \
    --report_path kahm_evaluation_report.md
```

## Integration with Project

- **Inputs**: All embedding indices and models
- **Output**: Evaluation report (Markdown)
- **Dependencies**: Query set, corpus labels
- **Purpose**: Final validation of KAHM method

## Key Features

### Statistical Rigor
- **Bootstrap CIs**: 95% confidence intervals
- **Paired Tests**: Per-query differences
- **Multiple Metrics**: Comprehensive evaluation

### Publication Ready
- **Markdown Tables**: GitHub-flavored
- **Three Storylines**: Clear narrative
- **Reproducible**: All settings recorded

### Alignment Analysis
- **Cosine Alignment**: Embedding-space similarity
- **Neighborhood Overlap**: Jaccard similarity of top-k
- **Law-Level Overlap**: Aggregated to law types

### Majority-Vote Routing
- **Threshold Sweeps**: Coverage vs accuracy
- **Optimal Thresholds**: Maximize precision/accuracy
- **Decomposition**: Understand contribution of coverage vs precision

## Design Decisions

1. **Why Three Methods?**
   - Baseline (IDF-SVD)
   - Target (Mixedbread)
   - Proposed (KAHM)

2. **Why Law-Level Metrics?**
   - Legal retrieval is about finding relevant laws
   - Sentences are means to an end
   - More interpretable than sentence-level metrics

3. **Why Paired Bootstrap?**
   - Accounts for query-to-query variation
   - More powerful than unpaired tests
   - Standard in IR evaluation

4. **Why Storylines?**
   - Clear narrative for publication
   - Addresses multiple research questions
   - Comprehensive evaluation

## Output Report Structure

1. **Abstract**: Summary of results
2. **Methods**: Evaluation protocol
3. **Results**:
   - Main retrieval metrics
   - Comparative analyses
   - Majority-vote behavior
   - Alignment statistics
4. **Reproducibility**: Complete settings

## Performance Considerations

- **FAISS Search**: Fast similarity search
- **Bootstrap**: 5000 samples by default
- **Memory**: Loads all indices into memory
- **Time**: Minutes to hours depending on query set size

## Key Metrics Explained

### Hit@k
- Binary: 1 if consensus law in top-k, else 0
- Averages over queries
- Measures retrieval recall

### MRR@k (Unique Laws)
- Forms unique law list from top-k
- Reciprocal rank of consensus law
- Accounts for duplicate laws in results

### Majority Accuracy
- Majority law in top-k
- Predominance threshold (e.g., ≥ 50%)
- Measures vote-based routing accuracy

### Cosine Alignment
- Mean cosine similarity between embeddings
- Measures embedding-space similarity
- Higher = more similar representations

