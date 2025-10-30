"""
RAG Server Startup Script
This script starts the FastAPI server for the Next Level Education RAG Assistant
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
project_root = Path(__file__).parent
env_path = project_root / ".env"
load_dotenv(env_path)

# Add src to path
sys.path.append(str(project_root / "src"))

from config.settings import settings
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Start the RAG server"""
    logger.info("Starting Next Level Education RAG Server...")

    # Ensure we're working from the project root
    os.chdir(project_root)
    logger.info(f"Working directory: {os.getcwd()}")

    # Check environment variables
    if not settings.openai_api_key:
        logger.error("OPENAI_API_KEY environment variable is required")
        logger.error("Please create a .env file with your OpenAI API key")
        sys.exit(1)

    # Check data directory
    data_dir = project_root / settings.data_dir
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    logger.info(f"Data directory: {data_dir}")
    logger.info(f"OpenAI model: {settings.openai_model}")
    logger.info(f"Server will run on: http://{settings.api_host}:{settings.api_port}")

    # Start the server files
    try:
        uvicorn.run(
            "src.api.chat_api:app",  # Using SmartRAGAgent with intent classification
            host=settings.api_host,
            port=settings.api_port,
            reload=settings.api_debug,
            log_level="info",
        )
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
