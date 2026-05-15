import uuid
import numpy as np

from ai_legal_assistant.ingestion.pdf_loader import PDFLoader
from ai_legal_assistant.ingestion.text_cleaner import TextCleaner

from ai_legal_assistant.chunking.legal_chunker import LegalChunker

from ai_legal_assistant.embeddings.embedding_generator import (
    EmbeddingGenerator
)

from ai_legal_assistant.vectorstore.faiss_store import (
    FAISSStore
)

from ai_legal_assistant.retrieval.hybrid_retriever import (
    HybridRetriever
)

from ai_legal_assistant.generation.draft_generator import (
    DraftGenerator
)


class LegalAssistantPipeline:

    def __init__(self):

        self.loader = PDFLoader()

        self.cleaner = TextCleaner()

        self.chunker = LegalChunker()

        self.embedding_generator = EmbeddingGenerator(
            "BAAI/bge-small-en-v1.5"
        )

        self.generator = DraftGenerator(
            model_name="google/flan-t5-base"
        )

    def process_document(
        self,
        pdf_path: str
    ):

        raw_text = self.loader.load(pdf_path)

        cleaned_text = self.cleaner.clean(raw_text)

        document_id = str(uuid.uuid4())

        chunks = self.chunker.chunk_text(
            document_id=document_id,
            text=cleaned_text
        )

        return chunks

    def build_vector_store(
        self,
        chunks
    ):

        if not chunks:
            raise ValueError(
                "Document processing returned no chunks. Verify the PDF contains extractable text."
            )

        chunk_texts = [
            chunk.text
            for chunk in chunks
        ]

        embeddings = self.embedding_generator.generate(
            chunk_texts
        )

        embeddings = np.array(embeddings, dtype="float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.size == 0:
            raise ValueError("Embedding generation returned empty results.")

        dimension = embeddings.shape[-1]

        vector_store = FAISSStore(dimension)

        vector_store.add(
            embeddings,
            chunks
        )

        return vector_store

    def retrieve_evidence(
        self,
        query,
        chunks,
        vector_store
    ):

        retriever = HybridRetriever(
            chunks,
            self.embedding_generator,
            vector_store
        )

        evidence = retriever.retrieve(
            query=query,
            top_k=5
        )

        return evidence

    def generate_draft(
        self,
        query,
        evidence
    ):

        return self.generator.generate(
            query=query,
            evidence_chunks=evidence
        )

    def run(
        self,
        pdf_path: str,
        query: str
    ):

        chunks = self.process_document(
            pdf_path
        )

        vector_store = self.build_vector_store(
            chunks
        )

        evidence = self.retrieve_evidence(
            query,
            chunks,
            vector_store
        )

        draft = self.generate_draft(
            query,
            evidence
        )

        return {
            "draft": draft,
            "evidence": evidence
        }



# import uuid

# from ai_legal_assistant.ingestion.pdf_loader import PDFLoader
# from ai_legal_assistant.ingestion.text_cleaner import TextCleaner
# from ai_legal_assistant.chunking.legal_chunker import LegalChunker
# from ai_legal_assistant.embeddings.embedding_generator import EmbeddingGenerator
# from ai_legal_assistant.vectorstore.faiss_store import FAISSStore
# from ai_legal_assistant.retrieval.hybrid_retriever import HybridRetriever
# from ai_legal_assistant.generation.draft_generator import DraftGenerator

# class LegalAssistantPipeline:

#     def __init__(self):

#         self.loader = PDFLoader()

#         self.cleaner = TextCleaner()

#         self.chunker = LegalChunker()

#         self.embedding_generator = EmbeddingGenerator(
#             "BAAI/bge-small-en-v1.5"
#         )

#         self.generator = DraftGenerator()

#     def run(self, pdf_path: str, query: str):

#         raw_text = self.loader.load(pdf_path)

#         cleaned_text = self.cleaner.clean(raw_text)

#         document_id = str(uuid.uuid4())

#         chunks = self.chunker.chunk_text(
#             document_id=document_id,
#             text=cleaned_text
#         )

#         chunk_texts = [chunk.text for chunk in chunks]

#         embeddings = self.embedding_generator.generate(chunk_texts)
#         embeddings = self.embedder.embed(documents)
#         print("embeddings shape:", embeddings.shape)

#         if embeddings.ndim == 1:
#             embeddings = embeddings[None, :]

#         dimension = embeddings.shape[-1]

#         #dimension = embeddings.shape[1]

#         vector_store = FAISSStore(dimension)

#         vector_store.add(embeddings, chunks)

#         retriever = HybridRetriever(
#             chunks,
#             self.embedding_generator,
#             vector_store
#         )


#         evidence = retriever.retrieve(query)

#         draft = self.generator.generate(query, evidence)

#         return {
#             "draft": draft,
#             "evidence": evidence
#         }




