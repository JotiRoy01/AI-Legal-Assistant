import numpy as np
import faiss


class FAISSStore:

    def __init__(self, dimension: int):
        self.index = faiss.IndexFlatL2(dimension)
        self.metadata = []

    def add(self, embeddings, chunks):

        embeddings = np.array(embeddings, dtype="float32")
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        self.index.add(embeddings)

        self.metadata.extend(chunks)

    def search(self, query_embedding, top_k=5):

        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_embedding, top_k)

        results = []

        for idx, score in zip(indices[0], distances[0]):

            chunk = self.metadata[idx]

            results.append({
                "chunk": chunk,
                "score": float(score)
            })

        return results