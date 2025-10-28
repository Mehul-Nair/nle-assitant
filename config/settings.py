"""
Configuration settings for Next Level Education RAG Assistant
"""

import os
from typing import List, Optional
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings"""

    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4.1-mini", env="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", env="OPENAI_EMBEDDING_MODEL"
    )

    # LlamaIndex Configuration
    chunk_size: int = Field(default=1024, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, env="CHUNK_OVERLAP")
    similarity_top_k: int = Field(default=5, env="SIMILARITY_TOP_K")

    # Data Configuration
    data_dir: str = Field(default="data", env="DATA_DIR")
    indices_dir: str = Field(default="indices", env="INDICES_DIR")

    # Domain Configuration
    allowed_domain: str = Field(default="nextleveled.com", env="ALLOWED_DOMAIN")

    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_debug: bool = Field(default=False, env="API_DEBUG")

    # Vector Store Configuration
    vector_store_type: str = Field(default="chroma", env="VECTOR_STORE_TYPE")
    chroma_persist_dir: str = Field(default="./chroma_db", env="CHROMA_PERSIST_DIR")

    # Workflow Configuration
    max_conversation_turns: int = Field(default=10, env="MAX_CONVERSATION_TURNS")
    session_timeout_minutes: int = Field(default=30, env="SESSION_TIMEOUT_MINUTES")

    # SSL Configuration
    verify_ssl: bool = Field(default=False, env="VERIFY_SSL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Ensure we look for .env in the project root
        env_file_path = Path(__file__).parent.parent / ".env"


# Global settings instance
settings = Settings()


# Content type mappings
CONTENT_TYPE_MAPPINGS = {"blog_post": "blog", "site_page": "site", "course": "products"}

# Document type priorities for retrieval
DOCUMENT_TYPE_PRIORITIES = {"blog_post": 1, "course": 2, "site_page": 3}

# Keywords for content classification
CONTENT_KEYWORDS = {
    "mortgage": ["mortgage", "loan", "lending", "mlo", "loan officer"],
    "education": ["education", "training", "course", "learning", "ce", "safe"],
    "compliance": ["compliance", "regulations", "guidelines", "nmls", "safe act"],
    "industry": ["industry", "market", "trends", "analysis", "outlook"],
}
