"""
FastAPI REST API for Next Level Education RAG Assistant
"""

from typing import Dict, Any, Optional
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from config.settings import settings
from src.workflows.chat_workflow import SessionManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Next Level Education RAG Assistant",
    description="AI assistant for nextleveled.com content",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize session manager
session_manager = SessionManager()


# Pydantic models
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    session_info: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    status: str
    message: str
    stats: Optional[Dict[str, Any]] = None


# API Routes
@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return HealthResponse(
        status="healthy",
        message="Next Level Education RAG Assistant is running",
        stats=session_manager.get_stats(),
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        stats = session_manager.get_stats()
        return HealthResponse(
            status="healthy", message="Service is operational", stats=stats
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Main chat endpoint"""
    try:
        logger.info(f"Processing chat request: {request.message[:100]}...")

        result = session_manager.process_message(
            message=request.message, session_id=request.session_id
        )

        return ChatResponse(
            response=result["response"],
            session_id=result["session_id"],
            session_info=result.get("session_info"),
        )

    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")


@app.get("/session/{session_id}")
async def get_session_info(session_id: str):
    """Get session information"""
    try:
        session_info = session_manager.get_session_info(session_id)
        if not session_info:
            raise HTTPException(status_code=404, detail="Session not found")

        return session_info

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting session info: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get session info: {str(e)}"
        )


@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    try:
        stats = session_manager.get_stats()
        return stats

    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.post("/rebuild-index")
async def rebuild_index():
    """Rebuild the vector index"""
    try:
        logger.info("Rebuilding vector index...")
        # This would trigger a rebuild - implement as needed
        return {"message": "Index rebuild initiated", "status": "success"}

    except Exception as e:
        logger.error(f"Error rebuilding index: {e}")
        raise HTTPException(status_code=500, detail=f"Index rebuild failed: {str(e)}")


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    logger.info("Starting Next Level Education RAG Assistant...")
    logger.info(f"Using OpenAI model: {settings.openai_model}")
    logger.info(f"Data directory: {settings.data_dir}")
    logger.info("Application startup complete")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Next Level Education RAG Assistant...")


if __name__ == "__main__":
    uvicorn.run(
        "src.api.chat_api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
    )
