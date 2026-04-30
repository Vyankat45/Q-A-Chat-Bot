"""
RAG Q&A Chatbot — Product PDF Assistant
Usage:
    python main.py --pdf docs/product_railing.pdf
    python main.py --pdf docs/product_railing.pdf --rebuild   # force re-ingest
"""

import argparse
import json
import os
import sys
from typing import List

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────
PERSIST_DIR = "db/chroma_db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# FIX: correct Groq model name (was "openai/gpt-oss-120b" — not a valid Groq model)
GROQ_MODEL = "openai/gpt-oss-120b"


# ── PDF Ingestion ─────────────────────────────────────────────────────────────

def partition_document(file_path: str):
    """Parse PDF into structured elements using Unstructured hi_res strategy."""
    if not os.path.exists(file_path):
        sys.exit(f"❌ PDF not found: {file_path}")

    print(f"📄 Partitioning: {file_path}")
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structures=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )
    print(f"   → {len(elements)} elements extracted")
    return elements


def create_chunks(elements):
    """Chunk elements by document title structure."""
    print("✂️  Chunking by title...")
    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )
    print(f"   → {len(chunks)} chunks created")
    return chunks


def separate_content_types(chunk):
    """Split a chunk into text, tables, and images."""
    content_data = {"text": chunk.text, "tables": [], "images": [], "types": ["text"]}

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            etype = type(element).__name__
            if etype == "Table":
                content_data["types"].append("table")
                content_data["tables"].append(
                    getattr(element.metadata, "text_as_html", element.text)
                )
            elif etype == "Image":
                if hasattr(element, "metadata") and hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def build_llm():
    """Instantiate the Groq LLM client."""
    api_key = os.getenv("GROK_API_KEY")
    if not api_key:
        sys.exit("❌ GROK_API_KEY not set in .env")
    return ChatOpenAI(
        model=GROQ_MODEL,
        base_url=GROQ_BASE_URL,
        api_key=api_key,
    )


def create_ai_summary(text: str, tables: List[str], images: List[str], llm) -> str:
    """Generate a searchable AI summary for a chunk that contains tables/images."""
    prompt_text = f"""You are creating a searchable description for document retrieval.

TEXT CONTENT:
{text}
"""
    if tables:
        prompt_text += "\nTABLES:\n"
        for i, table in enumerate(tables):
            prompt_text += f"Table {i + 1}:\n{table}\n\n"

    # FIX: instruction block was inside the `for table` loop — moved here (once, after all tables)
    prompt_text += """
YOUR TASK:
Generate a comprehensive, searchable description covering:
1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns in images)
5. Alternative search terms users might use

Make it detailed and searchable — prioritise findability over brevity.

SEARCHABLE DESCRIPTION:"""

    # Build multimodal message content
    message_content: list = [{"type": "text", "text": prompt_text}]
    for img_b64 in images:
        message_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
        )

    try:
        # FIX: was HumanMessage(content=prompt_text) — images were silently dropped
        response = llm.invoke([HumanMessage(content=message_content)])
        return response.content
    except Exception as e:
        print(f"     ⚠️  AI summary failed ({e}), using raw text fallback")
        summary = text[:300] + "..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks, llm) -> List[Document]:
    """Enrich every chunk with an AI summary when tables or images are present."""
    print("🧠 Summarising chunks with AI...")
    documents = []

    for i, chunk in enumerate(chunks):
        print(f"   Chunk {i + 1}/{len(chunks)}", end=" ")
        content = separate_content_types(chunk)

        if content["tables"] or content["images"]:
            print(f"→ AI summary ({content['types']})")
            enhanced = create_ai_summary(content["text"], content["tables"], content["images"], llm)
        else:
            print("→ raw text")
            enhanced = content["text"]

        documents.append(
            Document(
                page_content=enhanced,
                metadata={
                    "original_content": json.dumps(
                        {
                            "raw_text": content["text"],
                            "tables_html": content["tables"],
                            "images_base64": content["images"],
                        }
                    )
                },
            )
        )

    print(f"✅ {len(documents)} chunks ready")
    return documents


def create_vector_store(documents: List[Document]) -> Chroma:
    """Embed documents and persist to ChromaDB."""
    print("🔮 Embedding and storing in ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"✅ Vector store saved to {PERSIST_DIR}")
    return store


def load_vector_store() -> Chroma:
    """Load an existing ChromaDB vector store."""
    print(f"📂 Loading existing vector store from {PERSIST_DIR}...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


# ── Ingestion Pipeline ────────────────────────────────────────────────────────

def run_ingestion(pdf_path: str, llm) -> Chroma:
    """Full ingestion: parse → chunk → summarise → embed → store."""
    print("\n🚀 Starting ingestion pipeline")
    print("=" * 50)
    elements = partition_document(pdf_path)
    chunks = create_chunks(elements)
    documents = summarise_chunks(chunks, llm)
    db = create_vector_store(documents)
    print("🎉 Ingestion complete!\n")
    return db


# ── Answer Generation ─────────────────────────────────────────────────────────

def build_context(retrieved_docs: List[Document]) -> tuple[str, list]:
    """
    Build the prompt context string and collect any base64 images
    from the retrieved documents.
    """
    context_text = ""
    images_b64 = []

    for i, doc in enumerate(retrieved_docs):
        context_text += f"--- Document {i + 1} ---\n"

        if "original_content" in doc.metadata:
            original = json.loads(doc.metadata["original_content"])
            raw_text = original.get("raw_text", "")
            tables = original.get("tables_html", [])
            images = original.get("images_base64", [])

            if raw_text:
                context_text += f"TEXT:\n{raw_text}\n\n"
            if tables:
                context_text += "TABLES:\n"
                for j, tbl in enumerate(tables):
                    context_text += f"Table {j + 1}:\n{tbl}\n\n"
            images_b64.extend(images)
        else:
            context_text += doc.page_content + "\n\n"

    return context_text, images_b64


def generate_answer(
    query: str,
    retrieved_docs: List[Document],
    chat_history: list,
    llm,
) -> str:
    """Generate an answer using retrieved context and full conversation history."""
    context_text, images_b64 = build_context(retrieved_docs)

    system_prompt = """You are a helpful product assistant. Answer questions using only
the provided document context. If the documents don't contain enough information,
say so clearly. Be concise and accurate."""

    user_prompt = f"""DOCUMENT CONTEXT:
{context_text}

QUESTION: {query}

Please provide a clear, accurate answer based on the documents above.
ANSWER:"""

    # Build message list: system + history + current user message
    messages = [HumanMessage(content=system_prompt)]  # use as initial context message
    messages.extend(chat_history)  # prior turns for multi-turn awareness

    # FIX: was HumanMessage(content=prompt_text) — images were silently dropped
    message_content: list = [{"type": "text", "text": user_prompt}]
    for img_b64 in images_b64:
        message_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
        )
    messages.append(HumanMessage(content=message_content))

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        return f"❌ Error generating answer: {e}"


# ── Chat Loop ─────────────────────────────────────────────────────────────────

def chat(db: Chroma, llm):
    """Interactive CLI chat loop with conversation memory."""
    retriever = db.as_retriever(search_kwargs={"k": 3})
    chat_history: list = []  # stores HumanMessage / AIMessage objects

    print("\n" + "=" * 55)
    print("  📦 Product PDF Q&A Chatbot")
    print("  Type your question, or 'exit' / 'quit' to stop.")
    print("=" * 55 + "\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Bye!")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "bye"}:
            print("👋 Bye!")
            break

        # Retrieve relevant chunks
        retrieved_docs = retriever.invoke(query)

        # Generate answer with full conversation history
        answer = generate_answer(query, retrieved_docs, chat_history, llm)
        print(f"\nBot: {answer}\n")

        # Update conversation history for next turn
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=answer))

        # Keep history manageable (last 10 turns = 20 messages)
        if len(chat_history) > 20:
            chat_history = chat_history[-20:]


# ── Entry Point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="RAG Q&A Chatbot over a product PDF")
    parser.add_argument(
        "--pdf",
        default=os.path.join("docs", "product_railing.pdf"),
        help="Path to the product PDF (default: docs/product_railing.pdf)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-ingestion even if a vector store already exists",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    llm = build_llm()

    # FIX: skip expensive re-ingestion if DB already exists (unless --rebuild)
    if os.path.exists(PERSIST_DIR) and not args.rebuild:
        db = load_vector_store()
    else:
        db = run_ingestion(args.pdf, llm)

    chat(db, llm)


if __name__ == "__main__":
    main()