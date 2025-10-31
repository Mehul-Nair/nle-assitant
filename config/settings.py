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
    chunk_size: int = Field(default=600, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, env="CHUNK_OVERLAP")
    similarity_top_k: int = Field(default=5, env="SIMILARITY_TOP_K")
    # Retrieval Feature Flags
    use_llama_hybrid: bool = Field(default=True, env="USE_LLAMA_HYBRID")
    bm25_top_k: int = Field(default=60, env="BM25_TOP_K")
    vector_top_k: int = Field(default=40, env="VECTOR_TOP_K")
    fusion_num_queries: int = Field(default=3, env="FUSION_NUM_QUERIES")
    similarity_cutoff: float = Field(default=0.32, env="SIMILARITY_CUTOFF")
    use_parent_promotion: bool = Field(default=True, env="USE_PARENT_PROMOTION")
    parent_promotion_mode: str = Field(default="document", env="PARENT_PROMOTION_MODE")
    # Reranker
    use_reranker: bool = Field(default=False, env="USE_RERANKER")
    reranker_model: str = Field(default="BAAI/bge-reranker-base", env="RERANKER_MODEL")
    reranker_top_n: int = Field(default=20, env="RERANKER_TOP_N")

    # Semantic Router Flags
    semantic_router_enabled: bool = Field(default=True, env="SEMANTIC_ROUTER_ENABLED")
    router_min_confidence: float = Field(default=0.55, env="ROUTER_MIN_CONFIDENCE")
    router_temperature: float = Field(default=0.1, env="ROUTER_TEMPERATURE")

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

    # Memory (MemOS plaintext via local SDK)
    mem_enabled: bool = Field(default=True, env="MEM_ENABLED")
    mem_store_path: str = Field(default="./mem_store", env="MEM_STORE_PATH")
    mem_summarize_every_n_turns: int = Field(
        default=4, env="MEM_SUMMARIZE_EVERY_N_TURNS"
    )
    mem_summary_max_tokens: int = Field(default=150, env="MEM_SUMMARY_MAX_TOKENS")
    mem_timeout_ms: int = Field(default=500, env="MEM_TIMEOUT_MS")
    kv_cache_max_turns: int = Field(default=20, env="KV_CACHE_MAX_TURNS")

    # Graph memory (Neo4j)
    neo4j_uri: Optional[str] = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    neo4j_user: Optional[str] = Field(default="neo4j", env="NEO4J_USER")
    neo4j_password: Optional[str] = Field(default=None, env="NEO4J_PASSWORD")
    graph_ttl_days: int = Field(default=90, env="GRAPH_TTL_DAYS")

    # External Vector DB (Qdrant) optional
    qdrant_host: Optional[str] = Field(default=None, env="QDRANT_HOST")
    qdrant_port: Optional[int] = Field(default=None, env="QDRANT_PORT")
    qdrant_api_key: Optional[str] = Field(default=None, env="QDRANT_API_KEY")
    qdrant_collection: Optional[str] = Field(default=None, env="QDRANT_COLLECTION")
    qdrant_distance: Optional[str] = Field(default=None, env="QDRANT_DISTANCE")
    qdrant_vector_size: Optional[int] = Field(default=None, env="QDRANT_VECTOR_SIZE")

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
