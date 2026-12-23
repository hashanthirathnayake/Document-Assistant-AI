import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -------------------- App settings --------------------
st.set_page_config(page_title="AI Document Assistant", page_icon="📄", layout="wide")
st.title("📄 AI Document Assistant")
st.caption("Upload documents or load public Google Drive files, then ask questions grounded in their content.")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5


# -------------------- Text extraction --------------------
def extract_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract one record per PDF page, preserving its page number."""
    records = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            records.append({"filename": filename, "page": page_number, "text": text})
    return records


def extract_docx(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract paragraphs and tables from DOCX; page numbers aren't available."""
    document = Document(io.BytesIO(file_bytes))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    text = "\n".join(parts).strip()
    return [{"filename": filename, "page": None, "text": text}] if text else []


def extract_txt(file_bytes: bytes, filename: str) -> list[dict]:
    """Decode plain text using UTF-8, with a safe fallback."""
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    text = text.strip()
    return [{"filename": filename, "page": None, "text": text}] if text else []


def extract_md(file_bytes: bytes, filename: str) -> list[dict]:
    """Markdown is text; keep headings and formatting markers as useful context."""
    return extract_txt(file_bytes, filename)


def extract_document(file_bytes: bytes, filename: str) -> list[dict]:
    """Route a file to the matching extractor."""
    extension = Path(filename).suffix.lower()
    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".md": extract_md,
    }
    if extension not in extractors:
        raise ValueError(f"Unsupported file type: {extension}")
    return extractors[extension](file_bytes, filename)


# -------------------- Chunking and document processing --------------------
def chunk_records(records: list[dict], chunk_size: int = CHUNK_SIZE,
                  overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split each extracted record into overlapping chunks while retaining metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)
    for record in records:
        text = record["text"]
        for start in range(0, len(text), step):
            chunk_text = text[start:start + chunk_size].strip()
            if chunk_text:
                chunks.append({
                    "filename": record["filename"],
                    "page": record.get("page"),
                    "text": chunk_text,
                })
            if start + chunk_size >= len(text):
                break
    return chunks


@st.cache_resource
def load_embedding_model(model_name: str):
    """Load the embedding model once per Streamlit server process."""
    return SentenceTransformer(model_name)


def document_fingerprint(chunks: list[dict]) -> str:
    """Create a stable hash so identical document sets can reuse embeddings."""
    content = "\n".join(
        f'{chunk["filename"]}|{chunk.get("page")}|{chunk["text"]}' for chunk in chunks
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_vector_store(chunks: list[dict], model):
    """Embed chunks once and create a FAISS cosine-similarity index."""
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


# -------------------- Retrieval: semantic + keyword --------------------
def keyword_scores(question: str, chunks: list[dict]) -> list[float]:
    """Score each chunk by the proportion of meaningful question words it contains."""
    words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", question.lower()))
    stop_words = {"what", "when", "where", "which", "who", "why", "how", "does",
                  "the", "and", "for", "with", "from", "that", "this", "are"}
    words -= stop_words
    if not words:
        return [0.0] * len(chunks)

    scores = []
    for chunk in chunks:
        text = chunk["text"].lower()
        matched = sum(1 for word in words if word in text)
        scores.append(matched / len(words))
    return scores


def hybrid_search(question: str, chunks: list[dict], index, model, top_k: int = TOP_K):
    """Combine FAISS semantic similarity and simple keyword overlap."""
    question_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    semantic_scores, _ = index.search(question_vector, len(chunks))
    semantic = semantic_scores[0].tolist()
    keywords = keyword_scores(question, chunks)

    ranked = []
    for i, chunk in enumerate(chunks):
        # Both scores are normalized to a roughly 0..1 range.
        semantic_score = max(0.0, min(1.0, semantic[i]))
        keyword_score = keywords[i]
        combined_score = 0.7 * semantic_score + 0.3 * keyword_score
        ranked.append({
            **chunk,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "score": combined_score,
        })
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:min(top_k, len(ranked))]


# -------------------- Google Drive loading --------------------
def load_drive_link(url: str) -> list[tuple[str, bytes]]:
    """Download public Drive file/folder links with gdown and return supported files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "drive_download"
        output_dir.mkdir()
        downloaded = gdown.download_folder(
            url=url, output=str(output_dir), quiet=True, use_cookies=False
        )
        if not downloaded:
            # Try a single public file link if folder download did not return files.
            file_path = gdown.download(url=url, output=str(output_dir / "drive_file"),
                                       quiet=True, fuzzy=True)
            downloaded = [file_path] if file_path else []

        files = []
        for item in downloaded:
            path = Path(item)
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append((path.name, path.read_bytes()))
        return files


# -------------------- Groq question answering --------------------
def answer_question(question: str, sources: list[dict], api_key: str) -> str:
    """Ask Groq to answer only from the retrieved document context."""
    client = Groq(api_key=api_key)
    context_parts = []
    for i, source in enumerate(sources, start=1):
        page_text = f', page {source["page"]}' if source.get("page") else ""
        context_parts.append(
            f'[Source {i}: {source["filename"]}{page_text}]\n{source["text"]}'
        )
    context = "\n\n".join(context_parts)

    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI document assistant. Answer the user's question using "
                    "ONLY the supplied document context. Do not use outside knowledge or "
                    "make up facts. If the context does not contain the answer, clearly say "
                    "that the information is not available in the provided documents. "
                    "Be concise and mention source labels when helpful."
                ),
            },
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
    )
    return response.choices[0].message.content or "The model returned an empty answer."


# -------------------- Streamlit UI --------------------
if "processed_fingerprint" not in st.session_state:
    st.session_state.processed_fingerprint = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "documents" not in st.session_state:
    st.session_state.documents = []

with st.sidebar:
    st.header("Add documents")
    uploaded_files = st.file_uploader(
        "Upload files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    st.markdown("**Or load public Google Drive files**")
    drive_url = st.text_input("Drive file or folder link")
    load_drive = st.button("Load from Google Drive")

    st.divider()
    st.caption("Drive links must be publicly accessible or shared so downloading is allowed.")
    st.caption("Scanned PDFs need OCR first; this app extracts selectable PDF text.")

new_documents = []
if uploaded_files:
    for uploaded in uploaded_files:
        new_documents.append((uploaded.name, uploaded.getvalue()))

if load_drive and drive_url.strip():
    try:
        with st.spinner("Downloading supported files from Google Drive..."):
            drive_documents = load_drive_link(drive_url.strip())
        if drive_documents:
            new_documents.extend(drive_documents)
            st.success(f"Loaded {len(drive_documents)} supported file(s) from Drive.")
        else:
            st.warning("No supported PDF, DOCX, TXT, or MD files were found.")
    except Exception as exc:
        st.error(f"Google Drive download failed: {exc}")

if new_documents:
    records = []
    errors = []
    for filename, file_bytes in new_documents:
        try:
            records.extend(extract_document(file_bytes, filename))
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
    if errors:
        for error in errors:
            st.warning(error)
    if records:
        chunks = chunk_records(records)
        fingerprint = document_fingerprint(chunks)
        if fingerprint != st.session_state.processed_fingerprint:
            with st.spinner("Creating document embeddings and FAISS index (first time only)..."):
                embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
                index, embeddings = build_vector_store(chunks, embedding_model)
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.embeddings = embeddings
            st.session_state.documents = records
            st.session_state.processed_fingerprint = fingerprint
            st.success("Documents processed and embeddings stored in session state.")
        else:
            st.info("These documents are already processed; reusing their embeddings.")

if st.session_state.documents:
    st.subheader("Loaded document information")
    st.write(f"**Documents extracted:** {len(st.session_state.documents)}")
    st.write(f"**Chunks created:** {len(st.session_state.chunks)}")
    with st.expander("View extracted text and metadata"):
        for record in st.session_state.documents:
            page_label = f" | Page {record['page']}" if record.get("page") else ""
            st.markdown(f"**{record['filename']}{page_label}**")
            st.text_area(
                "Extracted text", record["text"], height=150,
                key=f'extracted_{record["filename"]}_{record.get("page")}'
            )

    st.subheader("Ask your documents")
    question = st.text_input("Enter a question about the loaded documents")
    groq_api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

    if st.button("Ask question", type="primary", disabled=not question.strip()):
        if not groq_api_key:
            st.error("Add GROQ_API_KEY to .streamlit/secrets.toml or your environment.")
        else:
            try:
                embedding_model = load_embedding_model(EMBEDDING_MODEL_NAME)
                with st.spinner("Searching documents and generating an answer..."):
                    sources = hybrid_search(
                        question, st.session_state.chunks, st.session_state.index,
                        embedding_model, top_k=TOP_K
                    )
                    answer = answer_question(question, sources, groq_api_key)
                st.markdown("### Answer")
                st.write(answer)
                st.markdown("### Retrieved sources")
                for i, source in enumerate(sources, start=1):
                    page_label = f" | Page {source['page']}" if source.get("page") else ""
                    with st.expander(
                        f"Source {i}: {source['filename']}{page_label} "
                        f"(score {source['score']:.3f})"
                    ):
                        st.caption(
                            f"Semantic: {source['semantic_score']:.3f} | "
                            f"Keyword: {source['keyword_score']:.3f}"
                        )
                        st.write(source["text"])
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")
else:
    st.info("Upload a document or load a public Google Drive link to get started.")
