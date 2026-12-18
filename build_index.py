import time

from pathlib import Path

from ingestion.document_loader import load_documents
from ingestion.chunking import create_chunks
from ingestion.embedding import EmbeddingModel

from retrieval.vector_store import VectorStore


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "policy_corpus"

INDEX_PATH = BASE_DIR / "data" / "indexes"


def main():

    start = time.perf_counter()

    # Step 1: Load policy documents
    documents = load_documents(
        str(DATA_PATH)
    )

    print(f"\nDocuments loaded: {len(documents)}")

    if not documents:
        raise RuntimeError(
            "No policy documents found."
        )

    # Step 2: Create chunks
    chunks = create_chunks(documents)

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        raise RuntimeError(
            "No chunks generated."
        )

    # Step 3: Initialize embedding model
    embedding_model = EmbeddingModel()

    # Step 4: Generate document embeddings
    embeddings = embedding_model.embed_documents(
        chunks
    )

    print(f"Embedding shape: {embeddings.shape}")

    # Step 5: Initialize FAISS
    vector_store = VectorStore(
        dimension=embedding_model.dimension,
        model_name=embedding_model.model_name
    )

    # Step 6: Add vectors and metadata
    vector_store.add(
        chunks=chunks,
        embeddings=embeddings
    )

    print(f"Indexed vectors: {vector_store.size}")

    # Step 7: Persist the vector store
    vector_store.save(
        str(INDEX_PATH)
    )

    elapsed = time.perf_counter() - start

    print("\n--- Index Build Summary ---")

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Vectors:", vector_store.size)
    print("Dimensions:", vector_store.dimension)
    print("Index type: IndexFlatIP")
    print("Total build time:", round(elapsed, 3), "seconds")

    print("\nIndex build completed successfully.")


if __name__ == "__main__":
    main()