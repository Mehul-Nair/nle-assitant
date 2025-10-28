"""
Simplified API following create-llama patterns
"""

from typing import Dict, Any, Optional, List
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config.settings import settings
from src.workflows.simple_rag_server import NextLevelRAGServer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Next Level Education RAG Assistant",
    description="AI assistant for nextleveled.com content - following create-llama patterns",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG server
rag_server = NextLevelRAGServer()


# Pydantic models following create-llama patterns
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    max_tokens: Optional[int] = 300  # Increased to ensure 200-250 words (was 200)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    chat_history: Optional[List[Dict[str, str]]] = None
    max_tokens: Optional[int] = 300  # Increased to ensure 200-250 words (was 200)


class Response(BaseModel):
    response: str
    session_id: Optional[str] = None
    status: str
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    message: str
    stats: Optional[Dict[str, Any]] = None


# API Routes following create-llama patterns
@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(
        status="healthy",
        message="Next Level Education RAG Assistant is running",
        stats=rag_server.get_stats(),
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        stats = rag_server.get_stats()
        return HealthResponse(
            status="healthy", message="Service is operational", stats=stats
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/query", response_model=Response)
async def query(request: QueryRequest):
    """Query endpoint - similar to create-llama"""
    try:
        logger.info(f"Processing query: {request.query[:100]}...")

        # Update LLM max_tokens if specified
        if request.max_tokens and request.max_tokens != 300:
            rag_server.llm.max_tokens = request.max_tokens

        result = rag_server.query(query=request.query, session_id=request.session_id)

        return Response(
            response=result["response"],
            session_id=result.get("session_id"),
            status=result.get("status", "success"),
            error=result.get("error"),
        )

    except Exception as e:
        logger.error(f"Error in query endpoint: {e}")
        raise HTTPException(
            status_code=500, detail=f"Query processing failed: {str(e)}"
        )


@app.post("/chat", response_model=Response)
async def chat(request: ChatRequest):
    """Chat endpoint - similar to create-llama"""
    try:
        logger.info(f"Processing chat: {request.message[:100]}...")

        # Update LLM max_tokens if specified
        if request.max_tokens and request.max_tokens != 300:
            rag_server.llm.max_tokens = request.max_tokens

        result = rag_server.chat(
            message=request.message,
            session_id=request.session_id,
            chat_history=request.chat_history,
        )

        return Response(
            response=result["response"],
            session_id=result.get("session_id"),
            status=result.get("status", "success"),
            error=result.get("error"),
        )

    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


@app.post("/rebuild-index")
async def rebuild_index():
    """Rebuild the vector index"""
    try:
        logger.info("Rebuilding vector index...")

        # Rebuild the index
        rag_server.index_builder.rebuild_index()

        # Reinitialize the server with new index
        rag_server.initialize()

        return {
            "message": "Index rebuilt successfully",
            "status": "success",
            "stats": rag_server.get_stats(),
        }

    except Exception as e:
        logger.error(f"Error rebuilding index: {e}")
        raise HTTPException(status_code=500, detail=f"Index rebuild failed: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    try:
        stats = rag_server.get_stats()
        return stats

    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    logger.info("Starting Next Level Education RAG Assistant...")
    logger.info(f"Using OpenAI model: {settings.openai_model}")
    logger.info(f"Data directory: {settings.data_dir}")

    # Initialize RAG server
    rag_server.initialize()

    logger.info("Application startup complete")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Next Level Education RAG Assistant...")


if __name__ == "__main__":
    uvicorn.run(
        "src.api.simple_api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
    )
