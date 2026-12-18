from retrieval.factory import create_retriever


retriever = create_retriever()

query = "Please raise my limit, my salary went up."

for mode in ["semantic", "keyword", "hybrid"]:

    results = retriever.retrieve(
        query=query,
        top_k=10,
        mode=mode
    )

    print(f"\n--- {mode.upper()} RETRIEVAL ---")

    for rank, chunk in enumerate(results, start=1):

        document_id = chunk.get(
            "metadata", {}
        ).get("document_id")

        print(
            f"{rank}. "
            f"{document_id} | "
            f"{chunk['title']} | "
            f"{chunk['section']}"
        )