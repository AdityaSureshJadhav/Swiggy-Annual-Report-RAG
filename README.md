# 📊 Swiggy Annual Report – Smart RAG System

## 🚀 Overview
This project is a Hybrid Retrieval-Augmented Generation (RAG) system built using:

- FAISS (Semantic Search)
- BM25 (Keyword Search)
- Sentence Transformers
- Role-Aware Entity Extraction

The system allows users to ask questions from Swiggy Annual Report PDF and get grounded answers with source page numbers.

---

## 🔍 Features
- Hybrid Retrieval (FAISS + BM25)
- Extractive QA (No Hallucination)
- Role-aware extraction (CEO, CFO, etc.)
- Source page citation
- Fast and optimized with caching

---

## ▶ How to Run

1. Install dependencies:
# 📊 Swiggy Annual Report – Smart RAG System

## 🚀 Overview
This project is a Hybrid Retrieval-Augmented Generation (RAG) system built using:

- FAISS (Semantic Search)
- BM25 (Keyword Search)
- Sentence Transformers
- Role-Aware Entity Extraction

The system allows users to ask questions from Swiggy Annual Report PDF and get grounded answers with source page numbers.

---

## 🔍 Features
- Hybrid Retrieval (FAISS + BM25)
- Extractive QA (No Hallucination)
- Role-aware extraction (CEO, CFO, etc.)
- Source page citation
- Fast and optimized with caching

---

## ▶ How to Run

1. Install dependencies:
pip install -r requirements.txt


2. Run the app:

streamlit run app.py


---

## 🧠 Example Questions

- Who is the CEO?
- What was the net loss for FY24?
- What are the key risk factors?

---

## 📸 Demo Outputs

### CEO Query
![CEO Output](outputs/ceo_output.png)

### Financial Performance Query
![Financial Output](outputs/financial_output.png)

### Business Segment Query
![Business Segment Output](outputs/business_segment.png)

### Future Growth Strategy Query
![Future Growth Output](outputs/future_growths.png)