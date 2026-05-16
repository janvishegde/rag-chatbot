"""
ingest.py — Run this ONCE to load your PDF documents into Pinecone.
Uses HuggingFace local embeddings (no API key needed for embeddings).
Usage: python ingest.py
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag")

# ── 1. Load PDF documents ──────────────────────────────────────────────────────
PDF_FOLDER = "docs"

documents = []
for filename in os.listdir(PDF_FOLDER):
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(PDF_FOLDER, filename))
        documents.extend(loader.load())
        print(f"Loaded: {filename}")

if not documents:
    print("No PDFs found in the 'docs' folder! Please add PDF files and retry.")
    exit()

# ── 2. Split into chunks ───────────────────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks.")

# ── 3. Load local HuggingFace embedding model ─────────────────────────────────
# Downloads ~90MB once, then runs fully offline
print("Loading embedding model (first run downloads ~90MB)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("Embedding model ready.")

# ── 4. Create Pinecone index if it doesn't exist ──────────────────────────────
pc = Pinecone(api_key=PINECONE_API_KEY)

existing_indexes = [idx.name for idx in pc.list_indexes()]
if PINECONE_INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=384,  # all-MiniLM-L6-v2 = 384 dimensions
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Created Pinecone index: {PINECONE_INDEX_NAME}")
else:
    print(f"Using existing Pinecone index: {PINECONE_INDEX_NAME}")

# ── 5. Embed and upload to Pinecone ───────────────────────────────────────────
print("Embedding and uploading to Pinecone (may take a minute)...")
PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=PINECONE_INDEX_NAME,
)
print("✅ All documents embedded and uploaded to Pinecone successfully!")
