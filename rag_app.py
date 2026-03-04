# ==========================================
# 🚀 SWIGGY ANNUAL REPORT – SMART RAG SYSTEM
# Hybrid Retrieval + Role-Aware Extraction
# Fully Grounded | No Hallucination | Assignment Ready
# ==========================================

import streamlit as st
import fitz                    # PyMuPDF for PDF reading
import faiss                   # Fast vector similarity search
import numpy as np
import re
from rank_bm25 import BM25Okapi  # Keyword-based retrieval
from sentence_transformers import SentenceTransformer  # Embeddings

# ==========================================
#   PAGE CONFIGURATION
# ==========================================

# Wide layout makes it look more professional
st.set_page_config(page_title="Swiggy Report QA", layout="wide")

st.title("📊 Swiggy Annual Report – ")
st.caption("| AI Intelligence System |")

# Path of your annual report PDF
PDF_PATH = "swiggy_report.pdf"


# ==========================================
# 1️⃣ LOAD PDF (PAGE LEVEL CHUNKING)
# ==========================================

@st.cache_data
def load_pages(pdf_path):
    """
    WHY:
    - We chunk document at page level.
    - Each page becomes a retrieval unit.
    - Improves grounding & traceability (we can show page number).
    """

    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        text = doc.load_page(page_num).get_text()

        # Clean formatting issues (remove extra spaces, line breaks)
        clean_text = " ".join(text.split())

        # Avoid empty pages
        if len(clean_text) > 50:
            pages.append({
                "text": clean_text,
                "page": page_num + 1
            })

    doc.close()
    return pages


# ==========================================
# 2️⃣ LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedder():
    """
    WHY:
    - We use sentence-transformers to convert text into vectors.
    - Vectors allow semantic search (meaning-based search).
    - Cached so model loads only once (faster app).
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 3️⃣ BUILD HYBRID INDEX (FAISS + BM25)
# ==========================================

@st.cache_data
def build_indexes(pages):
    """
    WHY HYBRID?
    - FAISS → semantic similarity (understands meaning)
    - BM25 → keyword matching (exact financial terms)
    - Combining both = more accurate retrieval
    """

    embedder = load_embedder()
    texts = [p["text"] for p in pages]

    # Convert all pages into embeddings
    embeddings = embedder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # FAISS Index for fast cosine similarity
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)

    # BM25 keyword index
    tokenized = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized)

    return faiss_index, bm25


# ==========================================
# 4️⃣ HYBRID RETRIEVAL
# ==========================================

def retrieve_pages(query, faiss_index, bm25, pages):
    """
    Process:
    1. Get semantic similarity using FAISS
    2. Get keyword scores using BM25
    3. Combine both scores
    4. Return top relevant pages
    """

    embedder = load_embedder()

    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Semantic search
    D, I = faiss_index.search(query_embedding, k=40)

    faiss_scores = D[0]
    faiss_indices = I[0]

    # Keyword search
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top = np.argsort(bm25_scores)[-40:][::-1]

    # Combine both scores
    combined_scores = {}

    for score, idx in zip(faiss_scores, faiss_indices):
        combined_scores[idx] = combined_scores.get(idx, 0) + float(score)

    for idx in bm25_top:
        combined_scores[idx] = combined_scores.get(idx, 0) + float(bm25_scores[idx] * 0.7)

    ranked = sorted(combined_scores, key=combined_scores.get, reverse=True)

    return [pages[i] for i in ranked[:6]]


# ==========================================
# 5️⃣ ROLE-AWARE SMART EXTRACTION
# ==========================================

def extract_answer(query, retrieved_pages):
    """
    Two modes:
    1. Role-based questions → Return ONLY name (CEO, CFO, etc.)
    2. Normal questions → Return relevant paragraph
    """

    embedder = load_embedder()

    sentences = []
    sentence_pages = []

    # Break pages into sentences
    for page in retrieved_pages:
        split_sentences = re.split(r'(?<=[.!?]) +', page["text"])
        for s in split_sentences:
            if len(s) > 40:
                sentences.append(s)
                sentence_pages.append(page["page"])

    if not sentences:
        return "Not found in report.", []

    # Sentence embeddings
    sentence_embeddings = embedder.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = np.dot(sentence_embeddings, query_embedding.T).flatten()
    top_indices = np.argsort(scores)[-5:][::-1]

    best_sentences = [sentences[i] for i in top_indices]
    best_pages = list(set([sentence_pages[i] for i in top_indices]))

    query_lower = query.lower()

    # ==========================================
    # 🎯 ROLE MAP
    # ==========================================

    role_map = {
        "ceo": ["ceo", "chief executive officer"],
        "cfo": ["cfo", "chief financial officer"],
        "chairman": ["chairman"],
        "auditor": ["auditor"],
        "secretary": ["company secretary"]
    }

    # ==========================================
    # ROLE-AWARE ENTITY MODE
    # ==========================================

    for role, keywords in role_map.items():
        if role in query_lower:

            for sentence in best_sentences:
                if any(k in sentence.lower() for k in keywords):

                    # Extract proper name pattern
                    name_match = re.findall(
                        r'[A-Z][a-z]+(?:\s[A-Z][a-z]+)+',
                        sentence
                    )

                    if name_match:
                        return name_match[0], sorted(best_pages)

    # ==========================================
    # DEFAULT MODE → Paragraph Answer
    # ==========================================

    answer = " ".join(best_sentences)

    return answer, sorted(best_pages)


# ==========================================
# 6️⃣ MAIN APPLICATION FLOW
# ==========================================

if "loaded" not in st.session_state:
    with st.spinner("🔄 Indexing Annual Report..."):
        pages = load_pages(PDF_PATH)
        faiss_index, bm25 = build_indexes(pages)

        # Store in session for performance
        st.session_state.pages = pages
        st.session_state.faiss_index = faiss_index
        st.session_state.bm25 = bm25
        st.session_state.loaded = True

        st.success(f"✅ System Ready | {len(pages)} pages indexed")


# User input
query = st.text_input("💬 Ask ANYTHING from the report...")

if query:
    with st.spinner("🔍 Searching report..."):
        retrieved = retrieve_pages(
            query,
            st.session_state.faiss_index,
            st.session_state.bm25,
            st.session_state.pages
        )

        answer, source_pages = extract_answer(query, retrieved)

    st.subheader("📌 Answer")
    st.write(answer)

    st.subheader("📄 Source Pages")
    st.write(source_pages)