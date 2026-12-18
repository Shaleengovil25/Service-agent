import hashlib
import re


def split_into_sections(content: str) -> list:
    """
    Split Markdown documents by headings.
    Retain heading information with each section.
    """

    sections = []
    current_heading = "General"
    current_content = []

    for line in content.splitlines():

        heading = re.match(r"^(#{1,6})\s+(.+)", line)

        if heading:

            if current_content:
                sections.append({
                    "section": current_heading,
                    "content": "\n".join(current_content).strip()
                })

            current_heading = heading.group(2).strip()
            current_content = [line]

        else:
            current_content.append(line)

    if current_content:
        sections.append({
            "section": current_heading,
            "content": "\n".join(current_content).strip()
        })

    return sections


def chunk_text(text: str, chunk_size=1000, overlap=150):
    """
    Character-based chunking with overlap.
    Avoid splitting paragraphs when possible.
    """

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""

            start = 0

            while start < len(paragraph):
                end = start + chunk_size
                chunks.append(paragraph[start:end])

                if end >= len(paragraph):
                    break

                start = end - overlap

            continue

        candidate = (
            current + "\n\n" + paragraph
            if current else paragraph
        )

        if len(candidate) <= chunk_size:
            current = candidate

        else:
            if current:
                chunks.append(current)

            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def create_chunks(documents: list) -> list:
    """
    Convert loaded documents into metadata-rich chunks.
    """

    all_chunks = []

    for doc in documents:

        sections = split_into_sections(doc["content"])

        for section in sections:

            text_chunks = chunk_text(
                section["content"]
            )

            for index, text in enumerate(text_chunks):

                chunk_id = hashlib.sha256(
                    (
                        doc["filename"]
                        + text
                        + str(index)
                    ).encode()
                ).hexdigest()[:16]

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "source": doc["filename"],
                    "title": doc["title"],
                    "section": section["section"],
                    "metadata": doc["metadata"]
                })

    return all_chunks
