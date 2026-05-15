# AI-Legal-Assistant

A grounded legal drafting assistant that loads a PDF, chunks the text, generates embeddings, retrieves relevant evidence, and produces a draft using an LLM.

## Setup

Install the package in editable mode and its dependencies:

```bash
python -m pip install -e .
```

## Requirements

- Python 3.10+
- `tesseract` binary installed and on `PATH` if your PDFs are scanned images
- Optional: `git` for cloning the repository

## Run the pipeline

```bash
python experiments/scripts/run_pipeline.py
```

If you want to run without installing the package, use:

```bash
PYTHONPATH=src python experiments/scripts/run_pipeline.py
```

## Notes

- The project uses `sentence-transformers` for embeddings and `transformers` for draft generation.
- Scanned PDFs rely on Tesseract OCR; install it from https://github.com/tesseract-ocr/tesseract if needed.
