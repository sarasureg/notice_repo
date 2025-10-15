import os
import io
import json
import time
from typing import List, Tuple, Optional

import streamlit as st
import pandas as pd
import numpy as np

import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

from openai import OpenAI
from datetime import datetime


# ------------------------------
# App Config
# ------------------------------
st.set_page_config(
    page_title="University Notices Chatbot",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 University Notices Chatbot")
st.caption(
    "Upload PDF notices, build embeddings locally, and chat with DeepSeek via OpenRouter. "
    "The assistant answers using only the uploaded notices."
)


# ------------------------------
# Constants and File Paths
# ------------------------------
CSV_PATH = "notices_text.csv"
EMBEDDINGS_PATH = "embeddings.npy"
NOTICES_DIR = "notices"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3
MAX_CHARS_PER_DOC = 1200  # limit per doc to control prompt size


# ------------------------------
# Utilities: Cached resources
# ------------------------------
@st.cache_resource(show_spinner=False)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


# ------------------------------
# Data IO Functions
# ------------------------------
def _ensure_notices_dir() -> None:
    try:
        os.makedirs(NOTICES_DIR, exist_ok=True)
    except Exception as e:
        st.error(f"Unable to create '{NOTICES_DIR}' directory: {e}")
        raise

def _unique_path(base_dir: str, filename: str) -> str:
    name, ext = os.path.splitext(filename)
    candidate = os.path.join(base_dir, filename)
    if not os.path.exists(candidate):
        return candidate
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join(base_dir, f"{name}-{ts}{ext}")

def _save_uploaded_pdf(f: "st.runtime.uploaded_file_manager.UploadedFile") -> str:
    _ensure_notices_dir()
    path = _unique_path(NOTICES_DIR, f.name)
    try:
        with open(path, "wb") as out:
            out.write(f.getbuffer())
    except Exception as e:
        st.error(f"Failed to save {f.name}: {e}")
        raise
    return path


def extract_text_from_pdfs(files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> pd.DataFrame:
    records = []
    if not files:
        return pd.DataFrame(columns=["File", "Text"])

    progress = st.progress(0, text="Extracting text from PDFs...")
    for i, f in enumerate(files, start=1):
        try:
            saved_path = _save_uploaded_pdf(f)
            file_bytes = f.read()
            with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                full_text = []
                for page in doc:
                    txt = page.get_text("text")
                    if txt:
                        full_text.append(txt.strip())
                merged = "\n".join(full_text).strip()
                # store display name as file base name (not full path)
                records.append({"File": os.path.basename(saved_path), "Text": merged})
        except Exception as e:
            st.error(f"Failed to read {f.name}: {e}")
        finally:
            progress.progress(i / len(files))
    progress.empty()

    df = pd.DataFrame(records, columns=["File", "Text"])
    return df


def save_notices_csv(df: pd.DataFrame) -> None:
    df.to_csv(CSV_PATH, index=False)


def load_notices_csv() -> Optional[pd.DataFrame]:
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            # basic sanity
            if {"File", "Text"}.issubset(df.columns):
                return df
        except Exception as e:
            st.error(f"Error loading {CSV_PATH}: {e}")
    return None


def save_embeddings(emb: np.ndarray) -> None:
    np.save(EMBEDDINGS_PATH, emb)


def load_embeddings() -> Optional[np.ndarray]:
    if os.path.exists(EMBEDDINGS_PATH):
        try:
            emb = np.load(EMBEDDINGS_PATH)
            return emb
        except Exception as e:
            st.error(f"Error loading {EMBEDDINGS_PATH}: {e}")
    return None


# ------------------------------
# Embedding + Retrieval
# ------------------------------
def build_embeddings(texts: List[str]) -> np.ndarray:
    model = get_embedding_model()
    # show_progress_bar True for user feedback in console; Streamlit will still feel responsive
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    return np.array(emb, dtype=np.float32)


def ensure_embeddings(df: pd.DataFrame, force_recompute: bool = False) -> Optional[np.ndarray]:
    # Attempt to reuse if shapes align (simple heuristic)
    if not force_recompute and os.path.exists(EMBEDDINGS_PATH):
        emb = load_embeddings()
        if emb is not None and emb.shape[0] == len(df):
            return emb
        else:
            st.info("Existing embeddings do not match current notices. Please recompute.")
            return None

    # Compute fresh
    with st.spinner("Computing semantic embeddings..."):
        emb = build_embeddings(df["Text"].fillna("").tolist())
    save_embeddings(emb)
    st.success(f"Embeddings saved to {EMBEDDINGS_PATH}")
    return emb


def fit_index(embeddings: np.ndarray) -> NearestNeighbors:
    nn = NearestNeighbors(n_neighbors=TOP_K, metric="cosine")
    nn.fit(embeddings)
    return nn


def retrieve_context(
    question: str,
    df: pd.DataFrame,
    nn: NearestNeighbors,
    model: SentenceTransformer,
    top_k: int = TOP_K,
    max_chars: int = MAX_CHARS_PER_DOC,
) -> Tuple[str, List[Tuple[int, float]]]:
    q_emb = model.encode([question], normalize_embeddings=True)
    distances, indices = nn.kneighbors(q_emb, n_neighbors=top_k)
    # distances are cosine distances; similarity = 1 - distance
    matches = []
    parts = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        sim = 1.0 - float(dist)
        file_name = str(df.iloc[idx]["File"])
        text = str(df.iloc[idx]["Text"])[:max_chars]
        parts.append(f"[{rank}] File: {file_name}\n{text}")
        matches.append((int(idx), sim))
    context = "\n\n---\n\n".join(parts)
    return context, matches


# ------------------------------
# OpenRouter (DeepSeek) LLM call
# ------------------------------
def call_deepseek_openrouter(api_key: str, prompt: str) -> str:
    """
    Calls DeepSeek via OpenRouter using the OpenAI-compatible client.
    """
    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        resp = client.chat.completions.create(
            model="deepseek/deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful, polite university assistant. "
                        "Answer concisely using ONLY the provided notices. "
                        "If the notices do not contain the answer, say you don't have enough information. "
                        "Maintain a professional, academic tone."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"OpenRouter API error: {e}")


def build_prompt(question: str, context: str) -> str:
    return (
        "Use the following university notices to answer the question accurately and concisely.\n"
        "Only rely on the notices; do not fabricate information.\n\n"
        f"Notices Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "If the notices do not contain the answer, respond: "
        "\"I'm sorry, I don't have enough information in the provided notices to answer that.\""
    )


# ------------------------------
# Session State Init
# ------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "nn" not in st.session_state:
    st.session_state.nn = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of dicts: {"role": "user"/"assistant", "content": str}
if "model_loaded" not in st.session_state:
    # Lazy load to avoid initial delay,
    # but we'll touch it when needed (retrieval/chat).
    st.session_state.model_loaded = False

if st.session_state.df is None and os.path.exists(CSV_PATH):
    df_loaded = load_notices_csv()
    if df_loaded is not None and not df_loaded.empty:
        st.session_state.df = df_loaded
        emb = load_embeddings()
        if emb is not None and emb.shape[0] == len(df_loaded):
            st.session_state.embeddings = emb
            st.session_state.nn = fit_index(emb)


# ------------------------------
# Sidebar Controls
# ------------------------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenRouter API Key", type="password", help="Your OpenRouter key (used only for LLM calls).")
    recompute_on_upload = st.checkbox("Recompute embeddings when new PDFs are uploaded", value=True)
    st.caption("Model: all-MiniLM-L6-v2 • Retrieval: cosine similarity (top 3) • LLM: deepseek/deepseek-chat via OpenRouter")

    st.divider()
    st.subheader("Data Files")
    st.write(f"- CSV: {CSV_PATH} {'✅' if os.path.exists(CSV_PATH) else '❌'}")
    st.write(f"- Embeddings: {EMBEDDINGS_PATH} {'✅' if os.path.exists(EMBEDDINGS_PATH) else '❌'}")
    if os.path.isdir(NOTICES_DIR):
        try:
            count = len([n for n in os.listdir(NOTICES_DIR) if n.lower().endswith('.pdf')])
        except Exception:
            count = "?"
        st.write(f"- Notices folder: {NOTICES_DIR} (PDFs: {count}) ✅")
    else:
        st.write(f"- Notices folder: {NOTICES_DIR} ❌")

    if st.button("Recompute Embeddings", type="secondary", disabled=not os.path.exists(CSV_PATH)):
        df_loaded = load_notices_csv()
        if df_loaded is None or df_loaded.empty:
            st.error("No notices found. Please upload PDFs and extract text first.")
        else:
            emb = ensure_embeddings(df_loaded, force_recompute=True)
            if emb is not None:
                st.session_state.df = df_loaded
                st.session_state.embeddings = emb
                st.session_state.nn = fit_index(emb)
                st.success("Embeddings recomputed and index refreshed.")


# ------------------------------
# PDF Upload + Extraction
# ------------------------------
st.subheader("1) Upload and Extract Notices")

uploaded_files = st.file_uploader(
    "Upload multiple PDF notices",
    type=["pdf"],
    accept_multiple_files=True,
    help="Drop one or more PDF files here.",
)

col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("Process PDFs", type="primary", disabled=not uploaded_files):
        df = extract_text_from_pdfs(uploaded_files)
        if df is not None and not df.empty:
            save_notices_csv(df)
            st.session_state.df = df
            st.success(f"Extracted text from {len(df)} PDFs and saved to {CSV_PATH} ✅")

            if recompute_on_upload:
                emb = ensure_embeddings(df, force_recompute=True)
                if emb is not None:
                    st.session_state.embeddings = emb
                    st.session_state.nn = fit_index(emb)
        else:
            st.warning("No text extracted. Please verify your PDFs.")

with col_b:
    if st.button("Load Existing Data", type="secondary"):
        df = load_notices_csv()
        if df is not None and not df.empty:
            st.session_state.df = df
            st.info(f"Loaded {len(df)} notices from {CSV_PATH}")

            emb = load_embeddings()
            if emb is not None and emb.shape[0] == len(df):
                st.session_state.embeddings = emb
                st.session_state.nn = fit_index(emb)
                st.success("Loaded embeddings and built index.")
            else:
                st.warning("Embeddings missing or mismatch. Please compute embeddings.")
        else:
            st.error("No existing CSV found or file is invalid.")


# ------------------------------
# Preview Notices
# ------------------------------
st.subheader("2) Preview Notices (Optional)")
if st.session_state.df is not None and not st.session_state.df.empty:
    with st.expander("Show preview and select notice"):
        df = st.session_state.df
        st.dataframe(df.head(10), use_container_width=True)
        file_options = df["File"].tolist()
        preview_file = st.selectbox("Select a notice to preview:", file_options)
        if preview_file:
            row = df[df["File"] == preview_file].iloc[0]
            st.markdown(f"**File:** {row['File']}")
            st.text_area(
                "Notice Text",
                value=row["Text"][:4000],
                height=240,
                help="Showing first ~4000 characters for preview.",
            )


# ------------------------------
# Optional: Summarize a Notice
# ------------------------------
st.subheader("3) Summarize a Notice (Optional)")
if st.session_state.df is not None and not st.session_state.df.empty:
    col1, col2 = st.columns([2, 1])
    with col1:
        target_file = st.selectbox("Choose a notice to summarize:", st.session_state.df["File"].tolist(), key="summ_file")
    with col2:
        do_summary = st.button("Generate Summary", type="secondary", use_container_width=True)

    if do_summary:
        if not api_key:
            st.error("Please enter your OpenRouter API key in the sidebar to summarize.")
        else:
            row = st.session_state.df[st.session_state.df["File"] == target_file].iloc[0]
            notice_text = str(row["Text"])[:4000]
            prompt = (
                "Summarize the following university notice in 3-5 bullet points, focusing on key dates, actions, and "
                "important details. Maintain a polite, academic tone and be concise.\n\n"
                f"Notice:\n{notice_text}"
            )
            try:
                summary = call_deepseek_openrouter(api_key, prompt)
                st.markdown("**Summary:**")
                st.write(summary)
            except Exception as e:
                st.error(str(e))


# ------------------------------
# Ensure Embeddings/Index for Chat
# ------------------------------
if st.session_state.df is not None and not st.session_state.df.empty:
    if st.session_state.embeddings is None:
        st.info("No embeddings found. Click 'Recompute Embeddings' in the sidebar or 'Process PDFs' with recompute enabled.")
    else:
        if st.session_state.nn is None:
            st.session_state.nn = fit_index(st.session_state.embeddings)


# ------------------------------
# Chat Interface
# ------------------------------
st.subheader("4) Chat with the Notices")
st.caption("Ask questions like: “When are the semester exams?” or “Is there any holiday next week?”")

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Ask your question about the notices...")

if user_query:
    if not api_key:
        st.error("Please enter your OpenRouter API key in the sidebar before chatting.")
    elif st.session_state.df is None or st.session_state.df.empty:
        st.error("Please upload and extract notices first.")
    elif st.session_state.embeddings is None or st.session_state.nn is None:
        st.error("Embeddings not ready. Recompute embeddings from the sidebar.")
    else:
        # Lazy-load embedding model when first needed for chat
        if not st.session_state.model_loaded:
            _ = get_embedding_model()
            st.session_state.model_loaded = True

        # Append user message
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            try:
                context, matches = retrieve_context(
                    user_query,
                    st.session_state.df,
                    st.session_state.nn,
                    get_embedding_model(),
                    top_k=TOP_K,
                    max_chars=MAX_CHARS_PER_DOC,
                )
                prompt = build_prompt(user_query, context)
                # Show which files were used as context
                refs = [st.session_state.df.iloc[i]["File"] for i, _sim in matches]
                with st.expander("Context sources (top matches)"):
                    st.write(refs)

                placeholder.markdown("_Thinking..._")
                answer = call_deepseek_openrouter(api_key, prompt)
                placeholder.markdown(answer)

                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            except Exception as e:
                placeholder.markdown("")
                st.error(str(e))


# ------------------------------
# Footer Notes
# ------------------------------
st.divider()
st.caption(
    "This app uses local vector retrieval (SentenceTransformer all-MiniLM-L6-v2 with cosine similarity) "
    "and DeepSeek via OpenRouter for generation. "
    "Responses are strictly based on provided notices."
)
