from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.routes import router as api_router

app = FastAPI(title="Image retrieval RAG Prototype")

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# This part is for the API routes and serving static files (images) -- For local Reactjs frontend run.
app.include_router(api_router, prefix="/api")
app.mount("/data", StaticFiles(directory="data"), name="data")
