"""
FastAPI Backend for RAG-based Input Prediction App
"""
import os
from typing import List, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_system import RAGSystem
from gemini_client import GeminiClient

# Get project root path (parent directory of backend)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from project root
env_path = os.path.join(PROJECT_ROOT, '.env')
load_dotenv(dotenv_path=env_path)

# Initialize systems
rag_system: Optional[RAGSystem] = None
gemini_client: Optional[GeminiClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    global rag_system, gemini_client

    # Startup
    print("Initializing RAG system...")
    index_path = os.getenv("FAISS_INDEX_PATH", os.path.join(PROJECT_ROOT, "data/faiss_index"))
    rag_system = RAGSystem(index_path=index_path)

    print("Initializing Gemini client...")
    gemini_client = GeminiClient()

    # Test connection
    if gemini_client.test_connection():
        print("Gemini API connection successful!")
    else:
        print("Warning: Gemini API connection failed")

    print("Startup complete!")

    yield

    # Shutdown
    print("Shutting down...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="RAG Input Prediction API",
    description="Input prediction system using RAG and Gemini API",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    text: str
    num_suggestions: int = 3
    use_context: bool = True


class PredictionResponse(BaseModel):
    suggestions: List[str]
    context_used: List[str] = []


class SaveTextRequest(BaseModel):
    text: str


class SaveTextResponse(BaseModel):
    success: bool
    message: str


class StatsResponse(BaseModel):
    total_texts: int
    index_size: int


# API Endpoints
@app.get("/api")
async def root():
    """API Root endpoint"""
    return {"message": "RAG Input Prediction API", "status": "running"}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_text(request: PredictionRequest):
    """
    Predict text completions based on partial input

    Args:
        request: PredictionRequest containing partial text and options

    Returns:
        PredictionResponse with suggestions and context used
    """
    if not gemini_client or not rag_system:
        raise HTTPException(status_code=503, detail="Systems not initialized")

    try:
        # Search for relevant context if enabled
        context_texts = []
        if request.use_context and request.text:
            search_results = rag_system.search(request.text, k=3)
            context_texts = [result["text"] for result in search_results]

        # Generate predictions using Gemini
        suggestions = gemini_client.predict_completion(
            partial_text=request.text,
            context_texts=context_texts,
            num_suggestions=request.num_suggestions
        )

        return PredictionResponse(
            suggestions=suggestions,
            context_used=context_texts
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/save", response_model=SaveTextResponse)
async def save_text(request: SaveTextRequest):
    """
    Save completed text to the vector database

    Args:
        request: SaveTextRequest containing the completed text

    Returns:
        SaveTextResponse with success status
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        # Add text to RAG system
        rag_system.add_text(request.text)

        return SaveTextResponse(
            success=True,
            message=f"Text saved successfully. Total texts: {len(rag_system.texts)}"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Save failed: {str(e)}")


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get statistics about the vector database

    Returns:
        StatsResponse with database statistics
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    stats = rag_system.get_stats()
    return StatsResponse(**stats)


@app.get("/api/search")
async def search_similar(query: str, k: int = 5):
    """
    Search for similar texts in the database

    Args:
        query: Search query
        k: Number of results to return

    Returns:
        List of similar texts with scores
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        results = rag_system.search(query, k=k)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_system": rag_system is not None,
        "gemini_client": gemini_client is not None
    }


@app.get("/api/texts")
async def get_all_texts():
    """
    Get all saved texts from the database

    Returns:
        List of all saved texts with metadata
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        texts = rag_system.texts
        # Return in reverse order (most recent first)
        return {
            "texts": [
                {
                    "id": i,
                    "text": text,
                    "index": len(texts) - i
                }
                for i, text in enumerate(reversed(texts))
            ],
            "total": len(texts)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get texts: {str(e)}")


# Serve static files (frontend)
# Mount after API routes to avoid conflicts
frontend_path = os.path.join(PROJECT_ROOT, "frontend")
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))

    print(f"Starting server on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
