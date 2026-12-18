import json
import hashlib

from copy import deepcopy
from pathlib import Path

import faiss
import numpy as np


class VectorStore:

    def __init__(
        self,
        dimension: int,
        model_name: str
    ):
        self.dimension = dimension
        self.model_name = model_name

        self.index = faiss.IndexFlatIP(dimension)

        self.chunks = []

    @property
    def size(self) -> int:
        return self.index.ntotal

    def _validate_vectors(
        self,
        vectors: np.ndarray
    ) -> np.ndarray:
        """
        Validate vectors before passing them to FAISS.
        """

        vectors = np.ascontiguousarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:
            raise ValueError(
                "Vectors must be a 2D NumPy array."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Vectors contain NaN or infinite values."
            )

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError(
                "Vectors must be L2-normalized."
            )

        return vectors

    def add(
        self,
        chunks: list[dict],
        embeddings: np.ndarray
    ) -> None:
        """
        Add document chunks and corresponding vectors.
        """

        embeddings = self._validate_vectors(
            embeddings
        )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk count and embedding count must match."
            )

        if not chunks:
            return

        existing_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
        }

        new_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if len(new_ids) != len(set(new_ids)):
            raise ValueError(
                "Duplicate chunk IDs in input batch."
            )

        if existing_ids.intersection(new_ids):
            raise ValueError(
                "One or more chunks already exist in the index."
            )

        # Prepare metadata before modifying the index.
        new_chunks = deepcopy(chunks)

        self.index.add(embeddings)

        self.chunks.extend(new_chunks)

        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(
                "Index and chunk metadata are inconsistent."
            )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> list[dict]:
        """
        Retrieve the top-K most similar chunks.
        """

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_embedding = self._validate_vectors(
            query_embedding
        )

        if query_embedding.shape[0] != 1:
            raise ValueError(
                "Expected exactly one query embedding."
            )

        if self.size == 0:
            return []

        top_k = min(top_k, self.size)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):
            if index == -1:
                continue

            chunk = deepcopy(
                self.chunks[int(index)]
            )

            chunk["score"] = float(score)
            chunk["rank"] = len(results) + 1

            results.append(chunk)

        return results

    @staticmethod
    def _file_hash(path: Path) -> str:
        """
        Generate a SHA-256 checksum for a file.
        """

        return hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    def save(self, directory: str) -> None:
        """
        Persist FAISS index, chunks and manifest.
        """

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(
                "Cannot save inconsistent vector store."
            )

        index_path = directory / "policies.faiss"
        chunks_path = directory / "chunks.json"
        manifest_path = directory / "manifest.json"

        faiss.write_index(
            self.index,
            str(index_path)
        )

        with chunks_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                indent=2,
                ensure_ascii=False
            )

        manifest = {
            "schema_version": 1,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "index_type": "IndexFlatIP",
            "normalized": True,
            "total_chunks": self.size,
            "index_sha256": self._file_hash(
                index_path
            ),
            "chunks_sha256": self._file_hash(
                chunks_path
            )
        }

        with manifest_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=2
            )

        print(f"Vector store saved to: {directory}")

    @classmethod
    def load(
        cls,
        directory: str,
        expected_model_name: str,
        expected_dimension: int
    ) -> "VectorStore":
        """
        Load a previously persisted vector store.
        """

        directory = Path(directory)

        index_path = directory / "policies.faiss"
        chunks_path = directory / "chunks.json"
        manifest_path = directory / "manifest.json"

        with manifest_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            manifest = json.load(file)

        if manifest["schema_version"] != 1:
            raise ValueError(
                "Unsupported manifest schema version."
            )

        if manifest["model_name"] != expected_model_name:
            raise ValueError(
                "Embedding model does not match the index."
            )

        if manifest["dimension"] != expected_dimension:
            raise ValueError(
                "Embedding dimension does not match the index."
            )

        if manifest["index_type"] != "IndexFlatIP":
            raise ValueError(
                "Unsupported FAISS index type."
            )

        if manifest["normalized"] is not True:
            raise ValueError(
                "Index must contain normalized vectors."
            )

        if cls._file_hash(index_path) != manifest["index_sha256"]:
            raise ValueError(
                "FAISS index checksum mismatch."
            )

        if cls._file_hash(chunks_path) != manifest["chunks_sha256"]:
            raise ValueError(
                "Chunk metadata checksum mismatch."
            )

        store = cls(
            dimension=manifest["dimension"],
            model_name=manifest["model_name"]
        )

        store.index = faiss.read_index(
            str(index_path)
        )

        with chunks_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            store.chunks = json.load(file)

        if store.index.d != store.dimension:
            raise ValueError(
                "Loaded FAISS dimension is incorrect."
            )

        if store.index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError(
                "Loaded index has an incorrect similarity metric."
            )

        if not isinstance(store.index, faiss.IndexFlat):
            raise ValueError(
                "Loaded index is not a flat index."
            )

        if not (
            store.index.ntotal
            == len(store.chunks)
            == manifest["total_chunks"]
        ):
            raise ValueError(
                "Index, metadata and manifest counts do not match."
            )

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in store.chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs in persisted metadata."
            )

        return store