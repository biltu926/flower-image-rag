import traceback
from fastapi import APIRouter

from app.schemas.image_schema import QueryRequest
from app.services.retrieval_service import RetrievalService

router = APIRouter()
retriever = RetrievalService()

@router.post("/search")
def search(request: QueryRequest):
    try:
        results = retriever.search_images(
            request.query,
            request.top_k
        )
    except Exception as e:
        print(f"Error during search: {traceback.format_exc()}")
        return {"error": str(e)}
    return {
        "query": request.query,
        "results": results
    }
