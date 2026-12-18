import numpy as np
import torch

from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    MODEL_NAME = "BAAI/bge-small-en-v1.5"

    QUERY_INSTRUCTION = (
        "Represent this sentence for searching "
        "relevant passages: "
    )

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        batch_size: int = 16,
        device: str | None = None
    ):
        self.model_name = model_name
        self.batch_size = batch_size

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device

        print(f"Loading embedding model: {model_name}")
        print(f"Using device: {self.device}")

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            local_files_only=True
        )

        self.dimension = (
            self.model.get_embedding_dimension()
        )

        print(f"Embedding dimension: {self.dimension}")

    @staticmethod
    def prepare_document(chunk: dict) -> str:
        """
        Add document and section context to chunk text.
        The original chunk remains unchanged.
        """

        return (
            f"Document: {chunk['title']}\n"
            f"Section: {chunk['section']}\n\n"
            f"{chunk['text']}"
        )

    def validate_token_lengths(
        self,
        texts: list[str]
    ) -> None:
        """
        Prevent silent truncation by the embedding model.
        """

        max_tokens = self.model.max_seq_length

        for index, text in enumerate(texts):

            tokens = self.model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )["input_ids"]

            if len(tokens) > max_tokens:
                raise ValueError(
                    f"Input {index} contains {len(tokens)} "
                    f"tokens. Maximum allowed: {max_tokens}."
                )

    def embed_documents(
        self,
        chunks: list[dict]
    ) -> np.ndarray:
        """
        Generate normalized embeddings for document chunks.

        Returns:
            NumPy array of shape (number_of_chunks, dimension)
        """

        if not chunks:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        texts = [
            self.prepare_document(chunk)
            for chunk in chunks
        ]

        self.validate_token_lengths(texts)

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:
        """
        Generate a normalized embedding for a search query.

        Returns:
            NumPy array of shape (1, dimension)
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        text = (
            self.QUERY_INSTRUCTION + query.strip()
        )

        self.validate_token_lengths([text])

        embedding = self.model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.ascontiguousarray(
            embedding,
            dtype=np.float32
        )