import math
import time

from copy import deepcopy

from ingestion.embedding import EmbeddingModel
from retrieval.vector_store import VectorStore
from retrieval.keyword_store import KeywordStore


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict]],
    top_k: int = 3,
    rrf_k: int = 60,
    weights: dict[str, float] | None = None
) -> list[dict]:
    """
    Combine ranked retrieval results using RRF.

    Deduplicate candidates by chunk_id.
    Preserve individual retrieval scores and ranks.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")

    if weights is None:
        weights = {
            name: 1.0
            for name in ranked_lists
        }

    if set(weights) != set(ranked_lists):
        raise ValueError(
            "Weights must match retrieval engine names."
        )

    if any(
        not math.isfinite(weight) or weight < 0
        for weight in weights.values()
    ):
        raise ValueError(
            "Weights must be finite and non-negative."
        )

    if not any(weights.values()):
        raise ValueError(
            "At least one weight must be positive."
        )

    fused = {}

    for engine_name, results in ranked_lists.items():

        weight = weights[engine_name]

        if weight == 0:
            continue

        seen_ids = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk {chunk_id} "
                    f"in {engine_name} results."
                )

            seen_ids.add(chunk_id)

            contribution = weight / (rrf_k + rank)

            if chunk_id not in fused:

                chunk = deepcopy(result)

                # Remove engine-specific ranking fields.
                chunk.pop("score", None)
                chunk.pop("rank", None)

                chunk["rrf_score"] = 0.0
                chunk["retrieval_details"] = {}

                fused[chunk_id] = chunk

            fused[chunk_id]["rrf_score"] += contribution

            fused[chunk_id]["retrieval_details"][
                engine_name
            ] = {
                "rank": rank,
                "score": float(result["score"]),
                "rrf_contribution": contribution
            }

    ranked_results = sorted(
        fused.values(),
        key=lambda chunk: (
            -chunk["rrf_score"],
            chunk["chunk_id"]
        )
    )

    final_results = ranked_results[:top_k]

    for rank, chunk in enumerate(
        final_results,
        start=1
    ):

        chunk["rank"] = rank
        chunk["score"] = chunk["rrf_score"]

    return final_results


class HybridRetriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        semantic_top_k: int = 10,
        keyword_top_k: int = 10,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0
    ):

        if semantic_top_k <= 0 or keyword_top_k <= 0:
            raise ValueError(
                "Candidate counts must be positive."
            )

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        if (
            vector_store.model_name
            != embedding_model.model_name
        ):
            raise ValueError(
                "Embedding model mismatch."
            )

        if (
            vector_store.dimension
            != embedding_model.dimension
        ):
            raise ValueError(
                "Embedding dimension mismatch."
            )

        # Ensure both retrieval engines use the
        # same corpus snapshot.
        semantic_chunks = {
            chunk["chunk_id"]: chunk
            for chunk in vector_store.chunks
        }

        keyword_chunks = {
            chunk["chunk_id"]: chunk
            for chunk in keyword_store.chunks
        }

        if semantic_chunks != keyword_chunks:
            raise ValueError(
                "Semantic and keyword corpus mismatch."
            )

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.keyword_store = keyword_store

        self.semantic_top_k = semantic_top_k
        self.keyword_top_k = keyword_top_k
        self.rrf_k = rrf_k

        self.weights = {
            "semantic": semantic_weight,
            "keyword": keyword_weight
        }

        if any(
            not math.isfinite(weight) or weight < 0
            for weight in self.weights.values()
        ):
            raise ValueError("Invalid retrieval weights.")

        if not any(self.weights.values()):
            raise ValueError(
                "At least one weight must be positive."
            )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid"
    ) -> list[dict]:
        """
        Standard retrieval interface.

        Supported modes:
            semantic
            keyword
            hybrid
        """

        response = self.retrieve_with_trace(
            query=query,
            top_k=top_k,
            mode=mode
        )

        return response["results"]

    def retrieve_with_trace(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid"
    ) -> dict:
        """
        Retrieve evidence with component-level timings.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if mode not in {
            "semantic",
            "keyword",
            "hybrid"
        }:
            raise ValueError(
                f"Unsupported retrieval mode: {mode}"
            )

        start = time.perf_counter()

        timings = {
            "embedding_ms": 0.0,
            "semantic_search_ms": 0.0,
            "keyword_search_ms": 0.0,
            "fusion_ms": 0.0
        }

        semantic_results = []
        keyword_results = []

        # Semantic retrieval
        if mode in {"semantic", "hybrid"}:

            component_start = time.perf_counter()

            query_embedding = (
                self.embedding_model.embed_query(query)
            )

            timings["embedding_ms"] = (
                time.perf_counter() - component_start
            ) * 1000

            component_start = time.perf_counter()

            candidate_k = (
                top_k
                if mode == "semantic"
                else max(top_k, self.semantic_top_k)
            )

            semantic_results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=candidate_k
            )

            timings["semantic_search_ms"] = (
                time.perf_counter() - component_start
            ) * 1000

        # Keyword retrieval
        if mode in {"keyword", "hybrid"}:

            component_start = time.perf_counter()

            candidate_k = (
                top_k
                if mode == "keyword"
                else max(top_k, self.keyword_top_k)
            )

            keyword_results = self.keyword_store.search(
                query=query,
                top_k=candidate_k
            )

            timings["keyword_search_ms"] = (
                time.perf_counter() - component_start
            ) * 1000

        # Select retrieval mode
        if mode == "semantic":

            results = semantic_results

        elif mode == "keyword":

            results = keyword_results

        else:

            component_start = time.perf_counter()

            results = reciprocal_rank_fusion(
                ranked_lists={
                    "semantic": semantic_results,
                    "keyword": keyword_results
                },
                top_k=top_k,
                rrf_k=self.rrf_k,
                weights=self.weights
            )

            timings["fusion_ms"] = (
                time.perf_counter() - component_start
            ) * 1000

        timings["total_ms"] = (
            time.perf_counter() - start
        ) * 1000

        return {
            "query": query,
            "mode": mode,
            "results": results,
            "trace": {
                "top_k": top_k,
                "semantic_candidates": len(
                    semantic_results
                ),
                "keyword_candidates": len(
                    keyword_results
                ),
                "returned_chunks": len(results),
                "timings": timings
            }
        }