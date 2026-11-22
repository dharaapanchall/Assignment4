"""CPSC 254 Assignment 4, Part 3: syllabus-grounded RAG using Nautilus gpt-oss."""

import hashlib
import json
import os
from pathlib import Path

import chromadb
import traceback
import pymupdf as fitz  # PyMuPDF
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "CPSC 254_SYL.pdf"
DB_PATH = ROOT / "chroma_db"
MANIFEST_PATH = ROOT / "rag_index_config.json"
COLLECTION_NAME = "cpsc254_syllabus"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
MODEL = "gpt-oss"
BASE_URL = "https://ellm.nrp-nautilus.io/v1"
EMBEDDING_METHOD = "Chroma default (all-MiniLM-L6-v2 ONNX)"

load_dotenv(ROOT / ".env")


def get_collection():
    """Create the local Chroma index once; reuse it when PDF/settings have not changed."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing syllabus: {PDF_PATH}")

    client = chromadb.PersistentClient(path=str(DB_PATH))
    fingerprint = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    expected = {
        "pdf_sha256": fingerprint,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_method": EMBEDDING_METHOD,
        "collection_name": COLLECTION_NAME,
    }

    if MANIFEST_PATH.exists():
        saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if saved == expected:
            try:
                collection = client.get_collection(COLLECTION_NAME)
                if collection.count() > 0:
                    print(f"Reusing saved Chroma index ({collection.count()} chunks).")
                    return collection
            except (ValueError, chromadb.errors.NotFoundError):
                pass

    try:
        client.delete_collection(COLLECTION_NAME)
    except (ValueError, chromadb.errors.NotFoundError):
        pass

    print("Building Chroma index from syllabus...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunk_texts, metadata, ids = [], [], []
    with fitz.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")
            for idx, piece in enumerate(splitter.split_text(page_text)):
                if not piece.strip():
                    continue
                ids.append(f"page{page_number}_chunk{idx}")
                chunk_texts.append(piece)
                metadata.append({"source": PDF_PATH.name, "page": page_number})

    if not ids:
        raise ValueError("No extractable syllabus text was found.")

    # Chroma's built-in embedding function runs locally, without an embedding API key.
    collection = client.get_or_create_collection(COLLECTION_NAME)
    collection.add(ids=ids, documents=chunk_texts, metadatas=metadata)
    MANIFEST_PATH.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print(f"Saved {len(ids)} chunks to {DB_PATH}")
    return collection


def answer_question(question: str) -> dict:
    """Retrieve syllabus excerpts and generate an answer using gpt-oss."""

    # Step 1: Retrieve relevant syllabus chunks from Chroma
    collection = get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas"],
    )

    # Step 2: Extract the retrieved text and page numbers
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    evidence = []
    context_parts = []

    for document, metadata in zip(documents, metadatas):
        page = metadata["page"]

        evidence.append({
            "page": page,
            "text": document
        })

        context_parts.append(
            f"[Page {page}]\n{document}"
        )

    context = "\n\n".join(context_parts)

    if not context:
        return {
            "question": question,
            "answer": "The syllabus does not provide enough information.",
            "sources": []
        }

    # Step 3: Connect to the Nautilus gpt-oss model
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    llm = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", BASE_URL)
    )

    # Step 4: Ask the model to answer using only the syllabus
    response = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant answering questions "
                    "about the CPSC 254 course syllabus. "
                    "Use ONLY the provided syllabus excerpts. "
                    "Do not invent information. "
                    "Cite the supporting syllabus page as (page N). "
                    "If the excerpts do not contain enough information, "
                    "say that the syllabus does not provide enough "
                    "information to answer the question."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Syllabus excerpts:\n{context}\n\n"
                    f"Question: {question}"
                )
            }
        ],
        temperature=0
    )

    # Step 5: Extract the generated answer
    answer = response.choices[0].message.content or ""

    # Step 6: Return the answer and supporting evidence
    return {
        "question": question,
        "answer": answer,
        "sources": evidence
    }


if __name__ == "__main__":
    print("CPSC 254 Syllabus RAG (type 'exit' to finish)")
    get_collection()

    while True:
        question = input("\nAsk a syllabus question: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = answer_question(question)
            print("\nAnswer:", result["answer"])
            print("\nRetrieved syllabus pages:",
                  sorted({source["page"] for source in result["sources"]}))

        except Exception as exc:
            print(f"Error: {exc}")
            traceback.print_exc()