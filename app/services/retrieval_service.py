import json

from app.db.chroma_db import ChromaDBClient
from app.services.embedding_service import get_text_embedding
from app.contants import INDEX_PATH, METADATA_PATH, COLLECTION_NAME
from app.utils.logger import get_logger


logger = get_logger(__name__)


class RetrievalService:
    def __init__(self):
        self.db_client = ChromaDBClient(index_path=INDEX_PATH, collection_name=COLLECTION_NAME)
        self.collection = self.db_client.get_collection()

        # Load metadata for filename/path mapping
        try:
            with open(METADATA_PATH, "r") as f:
                self.metadata = json.load(f)
        except Exception:
            self.metadata = {}

    def _normalize_embedding(self, emb):
        # chroma expects a 1-D list of floats for a single query
        try:
            # numpy arrays -> list
            if hasattr(emb, "tolist"):
                emb = emb.tolist()
        except Exception:
            pass

        # if shape is [ [floats...] ] -> unwrap
        if isinstance(emb, list) and len(emb) == 1 and isinstance(emb[0], (list, tuple)):
            emb = emb[0]

        return emb

    def search_images(self, query: str, top_k: int = 5):
        try:
            logger.info(f"Received search query: '{query}' with top_k={top_k}")

            query_embedding = get_text_embedding(query)
            query_embedding = self._normalize_embedding(query_embedding)

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "distances"],
            )

            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            hits = []
            for score, meta in zip(distances, metadatas):
                hits.append({
                    "score": float(score),
                    "filename": meta.get("filename") if isinstance(meta, dict) else None,
                    "path": meta.get("path") if isinstance(meta, dict) else None
                })

            return hits
        except Exception as e:
            logger.exception(f"Error during search")
            return []
    