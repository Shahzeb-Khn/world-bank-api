import hashlib
from typing import List


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of a file's contents."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def recursive_text_splitter(
    text: str, chunk_size: int = 500, overlap: int = 50
) -> List[str]:
    """
    Recursively splits text into chunks using paragraph → sentence → word boundaries.
    """
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: List[str] = []
    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(text: str, sep_index: int) -> List[str]:
        if sep_index >= len(separators):
            # Hard split
            return [
                text[i : i + chunk_size] for i in range(0, len(text), chunk_size - overlap)
            ]

        sep = separators[sep_index]
        if sep == "":
            return split_with_separator(text, sep_index + 1)

        parts = text.split(sep)
        result = []
        current = ""

        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.append(current.strip())
                if len(part) > chunk_size:
                    # Recursively split large part
                    sub = split_with_separator(part, sep_index + 1)
                    result.extend(sub[:-1])
                    current = sub[-1] if sub else part
                else:
                    current = part

        if current.strip():
            result.append(current.strip())

        return result

    raw_chunks = split_with_separator(text, 0)

    # Apply overlap: prepend tail of previous chunk to next chunk
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            chunks.append(chunk)
        else:
            prev_tail = chunks[-1][-overlap:] if overlap else ""
            chunks.append((prev_tail + " " + chunk).strip() if prev_tail else chunk)

    return [c for c in chunks if c.strip()]
