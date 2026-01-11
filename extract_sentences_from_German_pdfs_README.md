# extract_sentences_from_German_pdfs.py

## Purpose

Extracts meaningful sentences from Austrian legal PDFs (RIS format), labels them with law type and page number, and saves to Parquet format. This is the **entry point** of the data processing pipeline.

## Key Concepts

### 1. Sentence Splitting
- **Rule-based splitter**: Designed specifically for German legal text
- **Abbreviation protection**: Prevents false splits on legal abbreviations (e.g., "§ 1. Abs. 2")
- **Legal reference handling**: Correctly handles Austrian legal citations

### 2. Normalization Pipeline
1. **Header/Footer removal**: Strips RIS metadata (page numbers, URLs)
2. **Dehyphenation**: Rejoins words split across lines
3. **Heading normalization**: Preserves section/article numbers
4. **List marker handling**: Normalizes enumerations (1), a), (1), etc.

### 3. Recall-First Design
- **Maximizes recall**: Conservative filtering to preserve legal content
- **Minimal false positives**: Only drops trivial noise (page numbers, URLs)
- **Legal-aware**: Understands Austrian legal citation patterns

## Technical Details

### Input
- **Directory**: `ris_pdfs/` (default)
- **Format**: PDF files from Austrian RIS (Rechtsinformationssystem)
- **Content**: German legal texts with specific formatting

### Output
- **Format**: Parquet file (`ris_sentences.parquet`)
- **Columns**:
  - `sentence_id`: Unique identifier
  - `law_type`: PDF filename stem (e.g., "ABGB", "StGB")
  - `page`: Page number
  - `sentence`: Extracted sentence text
  - `source_file`: Original PDF filename

### Processing Steps

1. **PDF Extraction**:
   - Primary: PyMuPDF (robust, preserves reading order)
   - Fallback: pdfplumber (if PyMuPDF fails)

2. **Text Normalization**:
   - Strip RIS headers/metadata
   - Remove page artifacts
   - Normalize whitespace
   - Handle hyphenation

3. **Sentence Splitting**:
   - Protect abbreviations (replace dots with placeholder)
   - Split on punctuation
   - Restore abbreviations
   - Merge false boundaries (e.g., "§ 1." + "Abs. 2")

4. **Filtering**:
   - Minimal filtering (recall-first)
   - Drop only trivial noise
   - Preserve all legal content

## Why It's Used

1. **Standardized Input**: Provides consistent sentence-level corpus
2. **Preserves Legal Structure**: Maintains citations and references
3. **High Recall**: Minimizes loss of relevant legal content
4. **Reproducible**: Deterministic extraction pipeline

## Usage Example

```bash
python extract_sentences_from_German_pdfs.py \
    --input_dir ris_pdfs \
    --output ris_sentences.parquet \
    --recursive
```

## Integration with Project

- **Output feeds**: All embedding building scripts
- **Required for**: Corpus indexing and query evaluation
- **Standard format**: All downstream scripts expect this Parquet structure

## Key Functions

- `split_into_sentences()`: Main sentence splitting logic
- `is_semantically_meaningful()`: Conservative filtering
- `extract_pages_text()`: Robust PDF extraction with fallback
- `ris_pdfs_to_parquet()`: Complete pipeline function

## Design Decisions

1. **Why rule-based splitting?**: 
   - Legal text has specific patterns
   - Better recall than generic NLP tools
   - No external dependencies

2. **Why recall-first?**:
   - Legal content is valuable
   - Easier to filter later than recover lost content
   - Evaluation focuses on retrieval, not perfect sentences

3. **Why Parquet?**:
   - Efficient columnar storage
   - Preserves types
   - Fast I/O for large corpora

