import os
import traceback
from app.services.embedding_service import get_image_embedding
from app.db.chroma_db import ChromaDBClient
from app.contants import IMAGE_DIR, INDEX_PATH, COLLECTION_NAME
from app.utils.logger import get_logger

logger = get_logger(__name__)


def create_index():
    image_files = []
    embeddings = []
    ids = []
    metadatas = []
    chroma_collection = ChromaDBClient(
        index_path=INDEX_PATH, 
        collection_name=COLLECTION_NAME).get_collection()

    for file in os.listdir(IMAGE_DIR):
        if file.endswith((".jpg", ".jpeg", ".png")):
            image_files.append(file)

    logger.info(f"Total images found: {len(image_files)}")

    if len(image_files) == 0:
        logger.info("No images found. Check IMAGE_DIR.")
        return

    try:
        for idx, image_file in enumerate(image_files):
            logger.info(f"Processing {idx+1}/{len(image_files)}: {image_file}")
            path = os.path.join(IMAGE_DIR, image_file)
            embedding = get_image_embedding(path)
            
            embeddings.append(embedding[0].tolist())
            ids.append(str(idx))
            metadatas.append({
                "filename": image_file,
                "path": path
            })

        # Add to ChromaDB
        chroma_collection.add(
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )
    except:
        logger.exception("Error occurred while creating index:")
        return

    logger.info(f"Index created successfully! Added {len(embeddings)} images to ChromaDB.")


if __name__ == "__main__":
    create_index()