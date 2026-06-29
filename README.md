# PDF Knowledge Assistant — RAG Pipeline

> Retrieval Augmented Generation (RAG) over a private PDF knowledge base — built with scikit-learn, pdfplumber, and Plotly.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![RAG](https://img.shields.io/badge/Architecture-RAG-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?logo=plotly)

---

## What is RAG?

Retrieval Augmented Generation (RAG) is the architecture behind most production LLM applications. Instead of relying solely on a model's training data, RAG systems:

1. **Retrieve** relevant passages from a private knowledge base
2. **Augment** the LLM prompt with the retrieved context
3. **Generate** a grounded, factual answer

This eliminates hallucinations and allows LLMs to answer questions about private or recent data.

---

## Architecture

```
PDF Files
    │
    ▼
PDF Ingestion (pdfplumber)
    │
    ▼
Text Chunking (sliding window, 120 words, 25 overlap)
    │
    ▼
TF-IDF Vectorization (unigrams + bigrams)
    │
    ▼
Vector Store (in-memory cosine similarity index)
    │
    ▼
Query → Retriever → Top-K Chunks
    │
    ▼
[Production: LLM (Claude / GPT-4) generates answer from context]
    │
    ▼
Structured JSON Response
```

---

## Knowledge Base (3 PDFs)

| File | Topic | Chunks |
|---|---|---|
| `AI_Engineering_Guide.pdf` | RAG, LLMs, MLOps, Vector DBs | 4 |
| `Python_ML_Cookbook.pdf` | PyTorch, scikit-learn, Pandas, SQL | 4 |
| `German_AI_Market_2026.pdf` | Salaries, Skills, Employers | 4 |

---

## Test Results (6 Queries)

| Query | Best Match Document | Score |
|---|---|---|
| What is RAG and how does it work? | AI Engineering Guide | 0.086 |
| Junior AI Engineer salary in Germany? | German AI Market 2026 | 0.238 |
| How does PyTorch handle training? | Python ML Cookbook | 0.164 |
| Most demanded skills in German AI jobs? | German AI Market 2026 | 0.264 |
| What are vector databases used for? | AI Engineering Guide | 0.302 |
| How long does AI career transition take? | German AI Market 2026 | 0.235 |

---

## Visualizations

| File | Description |
|---|---|
| `chart1_retrieval_scores.html` | Retrieval similarity scores per query and document |
| `chart2_chunk_distribution.html` | Chunk length distribution by document |
| `chart3_similarity_heatmap.html` | Full query × chunk similarity heatmap |

---

## Getting Started

```bash
git clone https://github.com/Razafindriatsara/pdf-knowledge-assistant
cd pdf-knowledge-assistant
pip install pdfplumber scikit-learn pandas plotly
jupyter notebook pdf_knowledge_assistant.ipynb
```

---

## Tech Stack

- **pdfplumber** — PDF text extraction
- **scikit-learn** — TF-IDF vectorization + cosine similarity
- **NumPy / Pandas** — data manipulation
- **Plotly** — interactive HTML visualizations

---

## Production Extensions

- Replace TF-IDF with **sentence-transformers** (e.g. `all-MiniLM-L6-v2`) for semantic embeddings
- Replace in-memory store with **ChromaDB** or **Pinecone** for scalable vector search
- Replace template answers with **Claude API** or **GPT-4** for natural-language generation
- Add **LangChain** orchestration for multi-step reasoning chains
- Deploy as **FastAPI** service with PDF upload endpoint (→ Project 5)
- Add **reranking** with a cross-encoder model for higher precision retrieval
