import re

from copy import deepcopy

import numpy as np

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Generic tokenizer for natural language,
    structured identifiers and numerical values.
    """

    text = text.casefold()

    # Normalize comma-separated numbers.
    # Example: 1,50,000 -> 150000
    text = re.sub(
        r"(?<=\d),(?=\d)",
        "",
        text
    )

    pattern = (
        r"\d+(?:\.\d+)?%"
        r"|[a-z0-9]+(?:[-_][a-z0-9]+)+"
        r"|\d+(?:\.\d+)?"
        r"|[a-z0-9]+"
    )

    raw_tokens = re.findall(pattern, text)

    tokens = []

    for token in raw_tokens:

        # Preserve the original token.
        tokens.append(token)

        # Also index individual identifier components.
        if "-" in token or "_" in token:

            components = re.split(
                r"[-_]",
                token
            )

            tokens.extend(
                part for part in components
                if part
            )

        # Support numeric searches with or without %.
        elif token.endswith("%"):

            tokens.append(
                token[:-1]
            )

    return tokens


class KeywordStore:

    def __init__(
        self,
        chunks: list[dict],
        k1: float = 1.5,
        b: float = 0.75
    ):

        self.chunks = deepcopy(chunks)

        self.k1 = k1
        self.b = b

        self.index = None

        self.tokenized_corpus = []

        self.document_tokens = []

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):

            raise ValueError(
                "Duplicate chunk IDs in keyword corpus."
            )

        self._build_index()

    @property
    def size(self) -> int:

        return len(self.chunks)

    @staticmethod
    def prepare_document(chunk: dict) -> str:
        """
        Construct searchable text without modifying
        the original chunk.
        """

        metadata = chunk.get("metadata", {})

        document_id = metadata.get(
            "document_id",
            ""
        )

        return (
            f"{chunk.get('title', '')}\n"
            f"{chunk.get('section', '')}\n"
            f"{document_id}\n"
            f"{chunk['text']}"
        )

    def _build_index(self) -> None:
        """
        Build the BM25 index from the current chunks.
        """

        if not self.chunks:
            return

        self.tokenized_corpus = [
            tokenize(
                self.prepare_document(chunk)
            )
            for chunk in self.chunks
        ]

        if not any(self.tokenized_corpus):

            raise ValueError(
                "Keyword corpus contains no searchable tokens."
            )

        # Token sets allow explicit lexical match checking.
        self.document_tokens = [
            set(tokens)
            for tokens in self.tokenized_corpus
        ]

        self.index = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b
        )

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:
        """
        Retrieve top-K chunks using BM25.
        """

        if top_k <= 0:

            raise ValueError(
                "top_k must be greater than zero."
            )

        if not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        if self.index is None:
            return []

        # Avoid repeatedly weighting duplicate query terms.
        query_tokens = list(
            dict.fromkeys(
                tokenize(query)
            )
        )

        if not query_tokens:
            return []

        query_token_set = set(query_tokens)

        scores = self.index.get_scores(
            query_tokens
        )

        # Only consider chunks with actual token overlap.
        matching_indices = [

            index

            for index, tokens in enumerate(
                self.document_tokens
            )

            if query_token_set.intersection(tokens)

        ]

        if not matching_indices:
            return []

        # Sort by BM25 score, then chunk ID for
        # deterministic ordering when scores are tied.
        ranked_indices = sorted(
            matching_indices,
            key=lambda index: (
                -float(scores[index]),
                self.chunks[index]["chunk_id"]
            )
        )

        ranked_indices = ranked_indices[:top_k]

        results = []

        for rank, index in enumerate(
            ranked_indices,
            start=1
        ):

            chunk = deepcopy(
                self.chunks[index]
            )

            chunk["score"] = float(
                scores[index]
            )

            chunk["rank"] = rank

            results.append(chunk)

        return results