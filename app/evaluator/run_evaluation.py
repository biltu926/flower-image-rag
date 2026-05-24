from app.evaluator.embedding_evaluation import test_embedding_consistency, test_semantic_similarity, test_cross_modal_alignment

def run_evaluation():
    print("Starting Image RAG Evaluation...")
    
    # 1. Embedding quality tests
    print("\n1. Testing Embedding Quality...")
    test_embedding_consistency()
    test_semantic_similarity()
    test_cross_modal_alignment()

if __name__ == "__main__":
    run_evaluation()