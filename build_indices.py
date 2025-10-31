#!/usr/bin/env python3
"""
Index Building Script for Next Level Education RAG
This script builds/rebuilds the vector indices separately from server startup.
Run this when you want to update your indices with new data.
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv
import argparse

# Load environment variables
project_root = Path(__file__).parent
env_path = project_root / ".env"
load_dotenv(env_path)

# Add src to path
sys.path.append(str(project_root / "src"))

from config.settings import settings
from src.indexing.vector_store import VectorIndexBuilder

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Build or rebuild the vector indices"""
    logger.info("=" * 60)
    logger.info("Next Level Education - Index Building Script")
    logger.info("=" * 60)

    # Ensure we're working from the project root
    os.chdir(project_root)
    logger.info(f"Working directory: {os.getcwd()}")

    # Parse CLI args (prefer non-interactive usage)
    parser = argparse.ArgumentParser(description="Build/Reload indices")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild indices")
    args = parser.parse_args()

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
    logger.info(f"Indices directory: {settings.indices_dir}")
    logger.info(f"OpenAI model: {settings.openai_model}")
    logger.info(f"Embedding model: {settings.openai_embedding_model}")
    logger.info(
        f"Chunk size: {settings.chunk_size} | Overlap: {settings.chunk_overlap}"
    )

    try:
        # Initialize index builder
        logger.info("Initializing index builder...")
        index_builder = VectorIndexBuilder()

        # Check if indices already exist
        indices_dir = Path(settings.indices_dir)
        index_json = indices_dir / "index.json"
        if args.rebuild:
            logger.info("--rebuild flag detected. Rebuilding indices...")
            index = index_builder.rebuild_index()
            logger.info("✅ Indices rebuilt successfully!")
        elif index_json.exists():
            logger.info(
                "Existing indices found. Loading existing indices (use --rebuild to force rebuild)..."
            )
            index = index_builder.build_index(force_rebuild=False)
            logger.info("✅ Existing indices loaded successfully!")
        else:
            logger.info("No existing indices found. Building new indices...")
            index = index_builder.build_index(force_rebuild=True)
            logger.info("✅ New indices built successfully!")

        # Get index statistics
        stats = index_builder.get_index_stats()
        logger.info("=" * 60)
        logger.info("INDEX STATISTICS")
        logger.info("=" * 60)
        for key, value in stats.items():
            logger.info(f"{key}: {value}")

        logger.info("=" * 60)
        logger.info("Index building completed successfully!")
        logger.info("You can now start the server with: python server.py")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Failed to build indices: {e}")
        logger.error("Please check your configuration and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
