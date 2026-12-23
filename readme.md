# Streamlit AI Document Assistant

A beginner-friendly document Q&A app using Streamlit, Sentence Transformers, FAISS, hybrid retrieval, and Groq.

## Features

- Upload PDF, DOCX, TXT, and MD files.
- Extract text into records with filenames and PDF page numbers where available.
- Split text into overlapping chunks while retaining source metadata.
- Create normalized Sentence Transformers embeddings once per loaded document set.
- Keep chunks, embeddings, and FAISS index in Streamlit session state for reuse during questions.
- Search with FAISS semantic similarity plus keyword matching.
- Ask Groq questions using retrieved chunks as context; the system prompt instructs it not to use outside knowledge.
- Display the answer and retrieved source chunks with filename/page metadata.
- Download supported files from public/shared Google Drive file or folder links.

## Project files

```text
streamlit_ai_document_assistant/
├── app.py
├── requirements.txt
├── readme.md
└── .streamlit/
    └── secrets.toml  # create this yourself; don't commit it
```

## Requirements

Use Python 3.10 or newer. Python 3.11 is a good choice for a straightforward local setup.

## Install and run

```bash
python -m venv .venv
```

Activate it:

**Windows**
```powershell
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages and start Streamlit:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Add your Groq API key

Create `.streamlit/secrets.toml` beside `app.py`:

```toml
GROQ_API_KEY = "paste_your_groq_api_key_here"
```

Alternatively, set the `GROQ_API_KEY` environment variable. Never commit secrets.toml or expose your API key in source code.

## Google Drive

Paste a Google Drive file or folder share link in the sidebar. Files need to be publicly accessible or shared in a way that permits downloading. `gdown` supports public/shared links and some Google Workspace export formats. Private Drive content may require Google OAuth/Drive API access, which this simple demo does not implement.

## How it works

1. Extract text using a separate function for each file format.
2. Split extracted records into overlapping chunks.
3. Hash the processed chunk set to identify unchanged documents.
4. Encode chunks with `sentence-transformers/all-MiniLM-L6-v2`.
5. Build a FAISS inner-product index over normalized vectors (cosine similarity).
6. For each question, embed the question and combine semantic and keyword scores.
7. Send top chunks and the question to Groq.
8. Display the answer and source chunks.

## Notes and limitations

- Scanned/image-only PDFs require OCR; this app extracts selectable text.
- DOCX, TXT, and MD do not provide reliable page numbers through these extractors, so page metadata is `None`.
- Public Google Drive links only; private files may not download.
- Streamlit session state is session-local and temporary. It avoids re-embedding while the current session is active, but it is not a permanent on-disk vector database.
- The first embedding-model run downloads model files and can take a little time.
- Retrieval and prompting reduce unsupported answers but cannot guarantee a language model will never make a mistake. Check the displayed source chunks.
- Core package versions are pinned to versions checked against PyPI on Dec 21, 2026; Groq is given a minimum compatible version rather than a strict pin. Recheck package indexes before upgrading them in a production environment.
