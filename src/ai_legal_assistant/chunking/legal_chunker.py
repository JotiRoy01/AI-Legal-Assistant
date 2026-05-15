from typing import List
from ai_legal_assistant.models.chunk import Chunk
import uuid


class LegalChunker:

    def chunk_text(
        self,
        document_id: str,
        text: str,
        chunk_size: int = 500,
        overlap: int = 100
    ) -> List[Chunk]:

        words = text.split()

        chunks = []

        start = 0
        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            chunk = Chunk(
                chunk_id=str(uuid.uuid4()),
                document_id=document_id,
                text=chunk_text
            )

            chunks.append(chunk)

            start += chunk_size - overlap

        return chunks