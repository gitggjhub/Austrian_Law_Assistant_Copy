# run_pipeline_defaults.py

## Purpose

**End-to-end pipeline runner** that executes the entire project pipeline in sequence with default settings. Convenient script to run all stages from PDF extraction to evaluation.

## Key Concepts

### 1. Pipeline Stages
The script runs 7 stages in sequence:
1. **PDF Extraction**: Extract sentences from PDFs
2. **Mixedbread Embeddings**: Build semantic embeddings
3. **Query Embeddings**: Precompute query embeddings
4. **IDF-SVD Embeddings**: Build classical IR embeddings
5. **KAHM Training**: Train KAHM regressor
6. **KAHM Precomputation**: Precompute KAHM corpus embeddings
7. **Evaluation**: Run comprehensive evaluation

### 2. Default Settings
- **Uses Defaults**: All scripts run with default arguments
- **No Configuration**: No CLI arguments required
- **Sequential**: Runs stages one after another

### 3. Error Handling
- **Check Existence**: Verifies all scripts exist before running
- **Subprocess**: Uses subprocess to run each script
- **Failure**: Stops on first error (check=True)

## Technical Details

### Scripts Executed (in order)
1. `extract_sentences_from_German_pdfs.py`
2. `build_embedding_index_npz.py`
3. `build_query_embedding_index_npz.py`
4. `build_embedding_index_idf_svd_npz.py`
5. `train_kahm_embedding_regressor.py`
6. `precompute_kahm_corpus_npz.py`
7. `evaluate_three_embeddings.py`

### Execution
- **Python**: Uses `sys.executable` (current venv)
- **Working Directory**: Project directory
- **Sequential**: One script at a time
- **Output**: Prints each command before execution

## Why It's Used

1. **Convenience**: Run entire pipeline with one command
2. **Reproducibility**: Ensures correct order and defaults
3. **Documentation**: Shows complete pipeline flow
4. **Testing**: Verifies end-to-end functionality

## Usage Example

```bash
python run_pipeline_defaults.py
```

That's it! No arguments needed. The script will:
1. Check all scripts exist
2. Run each in sequence
3. Stop on any error
4. Print progress

## Integration with Project

- **Orchestrates**: All other scripts
- **Entry Point**: Main way to run full pipeline
- **Documentation**: Shows complete workflow

## Key Features

### Simplicity
- **No Arguments**: Just run it
- **Clear Output**: Prints each command
- **Error Handling**: Fails fast on errors

### Reproducibility
- **Default Settings**: Uses project defaults
- **Fixed Order**: Always same sequence
- **Deterministic**: Same inputs → same outputs

### Convenience
- **One Command**: Entire pipeline
- **No Manual Steps**: Fully automated
- **Progress Tracking**: Shows what's running

## Design Decisions

1. **Why Sequential?**
   - Dependencies between stages
   - Clear error messages
   - Easy to debug

2. **Why Defaults?**
   - Simplicity
   - Common use case
   - Can customize individual scripts

3. **Why Check Existence?**
   - Fail fast
   - Clear error messages
   - Better user experience

## Output

Each stage prints its own output. The script shows:
- Current command being executed
- Stage completion
- Final success message

## Time Estimate

Full pipeline takes:
- **Small Corpus** (< 10k sentences): 30-60 minutes
- **Medium Corpus** (10k-100k): 1-3 hours
- **Large Corpus** (> 100k): 3+ hours

Depends on:
- Corpus size
- GPU availability
- Hardware specifications

