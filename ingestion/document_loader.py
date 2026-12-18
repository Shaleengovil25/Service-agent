from pathlib import Path
import re
import hashlib


SUPPORTED_EXTENSIONS = {".md", ".txt"}


def extract_metadata(content: str) -> dict:
    """
    Extract generic key-value metadata from the
    document header. No policy-specific fields
    or document IDs are hardcoded.
    """

    metadata = {}

    lines = content.splitlines()

    for line in lines[:15]:
        # Supports pipe-separated metadata:
        # Document ID: ABC | Version: 1.0

        matches = re.findall(
            r"([A-Za-z][A-Za-z _-]*):\s*([^|]+)",
            line
        )

        for key, value in matches:
            metadata[key.strip().lower().replace(" ", "_")] = (
                value.strip()
            )

    return metadata


def extract_title(content: str) -> str:
    match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)

    if match:
        return match.group(1).strip()

    return "Untitled Document"


def load_documents(directory: str) -> list:
    """
    Load all supported documents recursively.
    """

    documents = []
    directory = Path(directory)

    for file_path in directory.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            continue

        metadata = extract_metadata(content)

        document = {
            "source": str(file_path),
            "filename": file_path.name,
            "title": extract_title(content),
            "metadata": metadata,
            "content": content
        }

        documents.append(document)

    return documents
