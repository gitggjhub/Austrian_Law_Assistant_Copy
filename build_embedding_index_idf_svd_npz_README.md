# build_embedding_index_idf_svd_npz.py

## Purpose

Builds **classical information retrieval embeddings** using TF-IDF + TruncatedSVD (LSA). This creates fast, interpretable embeddings that serve as the **input space** for KAHM regression.

## Key Concepts

### 1. IDF-SVD Pipeline
- **TF-IDF**: Term Frequency-Inverse Document Frequency weighting
- **TruncatedSVD**: Latent Semantic Analysis (dimensionality reduction)
- **Speed**: Much faster than transformer embeddings
- **Quality**: Lower semantic quality, but still useful for IR

### 2. Feature Engineering
- **Word n-grams**: 1-3 word sequences
- **Character n-grams**: 3-6 character sequences (handles OOV)
- **Feature Union**: Combines word and char features with weights
- **Normalization**: Optional L2 normalization after SVD

### 3. Preprocessing for Legal German
- **Paragraph normalization**: "§" → "paragraf"
- **Number handling**: Replace/keep/remove standalone numbers
- **Lowercasing**: Normalize case
- **Whitespace**: Normalize spaces

## Technical Details

### Input
- **Corpus**: `ris_sentences.parquet` (default)
- **Required columns**: `sentence_id`, `sentence`
- **Format**: Pandas DataFrame

### Output
- **NPZ**: `embedding_index_idf_svd.npz` (embeddings)
- **Joblib Model**: `idf_svd_model.joblib` (fitted pipeline)
- **Components Module**: `idf_svd_components.py` (auto-generated)

### Pipeline Components

1. **PreprocessTransformer**: German legal text preprocessing
2. **TfidfVectorizer (Word)**: Word-level TF-IDF
3. **TfidfVectorizer (Char)**: Character-level TF-IDF (optional)
4. **FeatureUnion**: Combines word + char features
5. **AdaptiveTruncatedSVD**: Dimensionality reduction (clips safely)
6. **Normalizer**: Optional L2 normalization

### Key Parameters

- **min_df/max_df**: Document frequency thresholds
- **max_features**: Vocabulary size limits
- **dim**: Target SVD dimension (e.g., 1024)
- **n_iter**: SVD iterations
- **transformer_weights**: Word vs char feature weighting

## Why It's Used

1. **Fast Embeddings**: 100x faster than transformers
2. **KAHM Input**: Regression maps from this space
3. **Baseline**: Comparison point for retrieval quality
4. **Interpretable**: TF-IDF features are human-readable
5. **Low Resource**: No GPU required

## Usage Example

```bash
python build_embedding_index_idf_svd_npz.py \
    --corpus ris_sentences.parquet \
    --out_npz embedding_index_idf_svd.npz \
    --out_model idf_svd_model.joblib \
    --dim 1024 \
    --min_df_word 1 --max_df_word 0.99 \
    --word_ngrams 1,3 --char_ngrams 3,6 \
    --number_mode replace
```

## Integration with Project

- **Input for KAHM**: Regressor maps IDF-SVD → Mixedbread
- **Query Embedding**: Fast query embedding via model
- **Baseline**: Comparison method in evaluation
- **Standalone**: Can be used for fast retrieval

## Key Features

### Adaptive SVD
- **Safe Dimension**: Automatically clips if dim > (n_samples-1)
- **Prevents Crashes**: Handles edge cases gracefully
- **Preserves Variance**: Reports explained variance ratio

### Preprocessing Flexibility
- **Number Modes**: replace/keep/remove
- **Legal-Aware**: Handles Austrian legal citations
- **Normalization**: Stable tokenization

### Model Serialization
- **Portable**: Uses importable module (not __main__)
- **Reproducible**: Can load model in other scripts
- **Metadata**: Tracks all hyperparameters

## Design Decisions

1. **Why TF-IDF + SVD?**
   - Classic IR method, proven effective
   - Fast and scalable
   - Good baseline for comparison

2. **Why Character n-grams?**
   - Handles out-of-vocabulary words
   - Captures morphological patterns
   - Important for German compound words

3. **Why AdaptiveTruncatedSVD?**
   - Prevents crashes on small corpora
   - Handles edge cases gracefully
   - Reports effective dimension

4. **Why Separate Model File?**
   - Need to transform queries later
   - Reusable across scripts
   - Preserves preprocessing pipeline

## Performance Characteristics

- **Speed**: ~1000x faster than transformers
- **Memory**: Moderate (depends on vocabulary size)
- **Quality**: Lower semantic quality, good for keyword matching
- **Scalability**: Handles millions of documents

## Output Files

1. **embedding_index_idf_svd.npz**:
   - `sentence_id`: Array of IDs
   - `embeddings`: (N, dim) float array
   - Metadata: Configuration, fingerprints

2. **idf_svd_model.joblib**:
   - Fitted sklearn Pipeline
   - Can transform new texts
   - Includes preprocessing + vectorization

3. **idf_svd_components.py**:
   - Auto-generated module
   - Ensures portable joblib loading
   - Contains PreprocessTransformer, AdaptiveTruncatedSVD

