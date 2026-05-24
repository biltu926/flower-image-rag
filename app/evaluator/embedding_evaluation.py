
import numpy as np
from scipy.spatial.distance import cosine
from app.utils.logger import get_logger

logger = get_logger(__name__)


from app.services.embedding_service import get_text_embedding, get_image_embedding

def test_embedding_consistency():
    """Test if embeddings are consistent"""
    text1 = "red roses"
    
    emb1 = get_text_embedding(text1)
    emb2 = get_text_embedding(text1)
    
    similarity = 1 - cosine(emb1[0], emb2[0])
    
    logger.info(f"Embedding consistency: {similarity:.6f}")
    assert similarity > 0.999, "Embeddings should be identical for same input"
    
def test_semantic_similarity():
    """Test if semantically similar queries have similar embeddings"""
    queries = [
        ("red roses", "crimson roses"),
        ("white flowers", "pale blooms"),
        ("sunflower", "yellow flower")
    ]
    
    logger.info("\nSemantic Similarity Tests:")
    for q1, q2 in queries:
        emb1 = get_text_embedding(q1)
        emb2 = get_text_embedding(q2)
        similarity = 1 - cosine(emb1[0], emb2[0])
        logger.info(f"  '{q1}' <-> '{q2}': {similarity:.4f}")

def test_cross_modal_alignment():
    """Test text-image embedding alignment"""
    # You'd need labeled image-text pairs for this
    test_pairs = [
        ("data/flowers/tulip_00004.jpg", "red roses"),
        ("data/flowers/daisies_00037.jpg", "white daisies"),
    ]
    
    logger.info("\nCross-Modal Alignment:")
    for img_path, text in test_pairs:
        img_emb = get_image_embedding(img_path)
        text_emb = get_text_embedding(text)
        similarity = 1 - cosine(img_emb[0], text_emb[0])
        logger.info(f"  {img_path} <-> '{text}': {similarity:.4f}")