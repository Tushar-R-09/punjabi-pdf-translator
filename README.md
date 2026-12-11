# Punjabi PDF Translator

Translate Unicode Punjabi (Gurmukhi) PDFs into **Hindi** and **English** while preserving the original document layout, tables, vector borders, numbers, IDs, and images.

## Features

- **Layout-Preserving PDF Rendering (`PyMuPDF`):** Extracts Gurmukhi text blocks, merges wrapped multi-line headers/paragraphs, redacts only the original Gurmukhi text (`PDF_REDACT_IMAGE_NONE` + `PDF_REDACT_LINE_ART_NONE`), and inserts HarfBuzz-shaped Hindi/English text boxes.
- **Open-Source Local Translation (`NLLB-200`):** Uses Meta's `facebook/nllb-200-distilled-600M` (`pan_Guru` → `hin_Deva` / `eng_Latn`), running locally on Apple Silicon (`mps`), CUDA (`cuda`), or CPU, with offline support via `HF_HUB_OFFLINE=1`.
- **Phonetic Name Transliteration:** Automatically transliterates personal names in structured fields (`ਨਾਮ`, `ਪਿਤਾ ਦਾ ਨਾਮ`, `ਪਤੀ ਦਾ ਨਾਮ`, `ਮਾਤਾ ਦਾ ਨਾਮ`, `ਹੋਰ`) into Devanagari and Romanized English instead of translating names literally.
- **Batch Folder Mode & Resumable Caching:** Processes entire folders of PDFs in one run, loads the model once, saves Hindi and English outputs into separate folders (`translated_hindi/` and `translated_english/`), skips already-translated PDFs, and caches translations in `.translation_cache.json`.
- **Google Drive Folder Downloader:** Includes `download_drive_pdfs.py` (`gdown`) to download PDFs from a public Google Drive folder with retry backoff and `%PDF` header verification.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
```

> On macOS, `translate_pdf.py` uses `/System/Library/Fonts/Kohinoor.ttc` (`Kohinoor Devanagari`) when available for crisp Hindi rendering, and falls back to PyMuPDF's built-in font otherwise.

## Usage

### 1. Translate a Single PDF

```bash
# Generate both <name>_hindi.pdf and <name>_english.pdf
.venv/bin/python translate_pdf.py path/to/input.pdf --lang both

# Hindi only or English only
.venv/bin/python translate_pdf.py path/to/input.pdf --lang hi -o output_hindi.pdf
.venv/bin/python translate_pdf.py path/to/input.pdf --lang en -o output_english.pdf
```

### 2. Batch Translate a Folder of PDFs

```bash
# Translates all PDFs in <input_folder> into translated_hindi/ and translated_english/
.venv/bin/python translate_pdf.py path/to/pdfs_folder --lang both

# Custom output folders
.venv/bin/python translate_pdf.py path/to/pdfs_folder --hindi-dir out_hi --english-dir out_en
```

For large batches on macOS, you can run offline (after the first model download) in the background while keeping the Mac awake:

```bash
nohup caffeinate -i env HF_HUB_OFFLINE=1 .venv/bin/python -u translate_pdf.py path/to/pdfs_folder > translate_batch.log 2>&1 &
```

### 3. Download PDFs from a Google Drive Folder

```bash
.venv/bin/python -u download_drive_pdfs.py "<GOOGLE_DRIVE_FOLDER_URL>" -o pdfs --workers 2
```

> **Note:** Google Drive enforces per-IP rate limits on large unauthenticated `gdown` downloads. `download_drive_pdfs.py` skips valid PDFs already on disk so you can safely re-run it later to resume.

## CLI Options (`translate_pdf.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `input_path` | — | Input Punjabi PDF file or folder of PDFs |
| `--lang` | `both` | Target language: `hi`, `en`, or `both` |
| `-o`, `--output` | — | Output file (single mode) or base output dir (folder mode) |
| `--hindi-dir` | `./translated_hindi` | Hindi output directory in folder mode |
| `--english-dir` | `./translated_english` | English output directory in folder mode |
| `--model` | `facebook/nllb-200-distilled-600M` | HuggingFace translation model ID |
| `--batch-size` | `32` | Model inference batch size |
| `--cache` | `.translation_cache.json` (folder mode) | Path to JSON translation cache |
| `--force` | `False` | Re-translate even if output PDF already exists |

## Limitations

- Requires **digital Unicode Gurmukhi** PDFs (`\u0A00`–`\u0A7F`). Scanned/image-only PDFs (requiring OCR) and legacy non-Unicode Gurmukhi fonts (e.g., AnmolLipi, Joy, Asees) are not supported without pre-processing.
- Text embedded inside raster images is not translated.
- Includes domain-specific terminology normalization tailored for Indian electoral rolls (`EXACT_GLOSSARIES` and `POST_REPLACEMENTS` in `translate_pdf.py`).
