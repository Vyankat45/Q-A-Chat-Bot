# 📦 Product PDF Q&A Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that reads a one-page product PDF and answers natural-language questions about it via an interactive CLI. Built with Unstructured, ChromaDB, HuggingFace Embeddings, and Groq LLM.

---

## 🏗️ Architecture

```
PDF File
   │
   ▼
Unstructured (hi_res OCR + table extraction)
   │
   ▼
Chunk by Title (max 3000 chars)
   │
   ▼
AI Summarisation (Grok LLM — enriches chunks with tables/images)
   │
   ▼
HuggingFace Embeddings (BAAI/bge-small-en-v1.5)
   │
   ▼
ChromaDB Vector Store (persisted locally)
   │
   ▼
CLI Chat Loop ──► Retrieve top-3 chunks ──► Groq LLM ──► Answer
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
  - **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
  - **macOS:** `brew install tesseract`
  - **Windows:** [Download installer](https://github.com/UB-Mannheim/tesseract/wiki)
- [Poppler](https://poppler.freedesktop.org/) (required by Unstructured for PDF rendering)
  - **Ubuntu/Debian:** `sudo apt install poppler-utils`
  - **macOS:** `brew install poppler`
  - **Windows:** [Download binaries](https://github.com/oschwartz10612/poppler-windows/releases)

### 2. Clone the repo

```bash
git clone https://github.com/your-username/product-pdf-chatbot.git
cd product-pdf-chatbot
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Tip:** Using a virtual environment is recommended:
> ```bash
> python -m venv .venv
> source .venv/bin/activate   # Windows: .venv\Scripts\activate
> pip install -r requirements.txt
> ```

### 4. Set up environment variables

Copy the example env file and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROK_API_KEY=your_grok_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Add your PDF

Place your product PDF inside the `docs/` folder. The default expected file is:

```
docs/product_railing.pdf
```

### 6. Run the chatbot

```bash
python main.py
```

Or point it at a different PDF:

```bash
python main.py --pdf docs/your_product.pdf
```

Force re-ingestion (if you swap the PDF or want to rebuild the vector store):

```bash
python main.py --pdf docs/product_railing.pdf --rebuild
```

---

## 💬 Example Session

```
===========================================================
  📦 Product PDF Q&A Chatbot
  Type your question, or 'exit' / 'quit' to stop.
===========================================================

You: What materials are used in the railing system?
Bot: The railing system uses marine-grade 316 stainless steel for all posts
     and fittings, with tempered glass panels available in 10mm or 12mm thickness.

You: What colors are available?
Bot: The system is available in three powder-coat finishes: Matte Black,
     Brushed Silver, and Pearl White.

You: exit
👋 Bye!
```

---

## 📁 Project Structure

```
.
├── docs/
│   └── product_railing.pdf     # Your product PDF goes here
├── db/
│   └── chroma_db/              # Auto-created on first run (persisted vector store)
├── main.py                     # Main application — ingestion + chat loop
├── .env                        # Your API keys (not committed)
├── .env.example                # Template for environment variables
├── requirements.txt
└── README.md
```

---

## ⚙️ CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--pdf` | `docs/product_railing.pdf` | Path to the product PDF |
| `--rebuild` | `False` | Force re-ingestion even if vector store exists |

---

## 🔧 Configuration

Key constants at the top of `main.py`:

| Constant | Value | Description |
|----------|-------|-------------|
| `PERSIST_DIR` | `db/chroma_db` | Where ChromaDB stores its data |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq LLM used for summarisation and Q&A |

---

## 🧠 How It Works

1. **Ingestion (one-time)** — The PDF is parsed using Unstructured's `hi_res` strategy, which runs OCR and detects tables and images. Elements are chunked by document title structure. Chunks containing tables or images are enriched with an AI-generated searchable summary via Groq. All chunks are embedded with a HuggingFace model and stored in a local ChromaDB instance.

2. **Chat** — On each question, the top 3 most relevant chunks are retrieved via cosine similarity search. The raw text, tables (HTML), and any images from those chunks are passed to the Groq LLM alongside the full conversation history, enabling accurate, context-aware multi-turn answers.

3. **Persistence** — The vector store is saved to disk after ingestion. Subsequent runs skip ingestion and load the existing store instantly unless `--rebuild` is passed.

---

## 📋 Requirements

- Python 3.10+
- Tesseract OCR (system install)
- Poppler (system install)
- Groq API key (free tier available)

---

## 📝 License

MIT