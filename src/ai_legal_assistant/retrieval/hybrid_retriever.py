from rank_bm25 import BM25Okapi
import numpy as np


class HybridRetriever:

    def __init__(self, chunks, embedding_generator, vector_store):

        self.chunks = chunks

        self.embedding_generator = embedding_generator

        self.vector_store = vector_store

        tokenized_chunks = [chunk.text.split() for chunk in chunks]
        if not tokenized_chunks:
            raise ValueError("Cannot initialize retriever with zero chunks.")

        self.bm25 = BM25Okapi(tokenized_chunks)

    def retrieve(self, query, top_k=5):

        query_tokens = query.split()

        bm25_scores = self.bm25.get_scores(query_tokens)

        query_embedding = self.embedding_generator.generate([query])[0]

        vector_results = self.vector_store.search(query_embedding, top_k=top_k)

        combined_results = []

        for result in vector_results:

            chunk = result["chunk"]

            chunk_index = self.chunks.index(chunk)

            bm25_score = bm25_scores[chunk_index]

            vector_score = result["score"]

            final_score = (0.4 * bm25_score) + (0.6 * (1 / (1 + vector_score)))

            combined_results.append({
                "chunk": chunk,
                "score": final_score
            })
        combined_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return combined_results[:top_k]