
import os
import chromadb
from chromadb.config import Settings


class ChromaDBClient:
    def __init__(self, index_path: str, collection_name: str = "flower_images"):
        self.index_path = index_path
        self.client = chromadb.PersistentClient(path=os.path.dirname(index_path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def get_collection(self):
        return self.collection
    