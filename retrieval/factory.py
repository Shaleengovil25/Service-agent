from pathlib import Path

from ingestion.embedding import EmbeddingModel
from retrieval.vector_store import VectorStore
from retrieval.keyword_store import KeywordStore
from retrieval.hybrid_retriever import HybridRetriever


BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_INDEX_PATH = (
    BASE_DIR / "data" / "indexes"
)


def create_retriever(
    index_path: str | Path = DEFAULT_INDEX_PATH,
    device: str | None = None,
    semantic_top_k: int = 10,
    keyword_top_k: int = 10,
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    keyword_weight: float = 1.0
) -> HybridRetriever:

    embedding_model = EmbeddingModel(
        device=device
    )

    vector_store = VectorStore.load(
        directory=str(index_path),
        expected_model_name=embedding_model.model_name,
        expected_dimension=embedding_model.dimension
    )

    keyword_store = KeywordStore(
        vector_store.chunks
    )

    retriever = HybridRetriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        keyword_store=keyword_store,
        semantic_top_k=semantic_top_k,
        keyword_top_k=keyword_top_k,
        rrf_k=rrf_k,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight
    )

    return retriever