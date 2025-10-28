"""
Simplified RAG system that works with current LlamaIndex versions
"""

from typing import List, Dict, Any, Optional
import logging
from llama_index.llms.openai import OpenAI
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.prompts import PromptTemplate

from config.settings import settings
from src.indexing.vector_store import VectorIndexBuilder, DomainValidator

logger = logging.getLogger(__name__)


class NextLevelRAGServer:
    """
    Simplified RAG server that works like create-llama
    """

    def __init__(self):
        self.index_builder = VectorIndexBuilder()
        self.query_engine = None
        self.retriever = None
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def initialize(self):
        """Initialize the server"""
        logger.info("Initializing Next Level RAG Server...")

        # Load existing index (don't build new one)
        try:
            self.index = self.index_builder.build_index(fail_if_no_index=True)
            self.retriever = self.index_builder.get_retriever(fail_if_no_index=True)
            logger.info("✅ Successfully loaded existing indices")
        except Exception as e:
            logger.error(f"❌ Failed to load existing indices: {e}")
            logger.error(
                "Please run 'python build_indices.py' first to build the indices"
            )
            raise Exception("No indices found. Please build indices first.")

        # Initialize LLM with optimized settings
        self.llm = OpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
            max_tokens=300,  # Increased to ensure 200-250 words (was 200)
        )

        # Create a custom prompt template for better course responses
        course_prompt = PromptTemplate(
            """You are a helpful assistant for Next Level Education (nextleveled.com). 
            You have access to information about courses, blog posts, and company information.

            Context information from Next Level Education:
            {context_str}

            Instructions:
            - When asked about courses, provide specific course details including names, prices, formats, durations, and NMLS IDs
            - Always cite the source URL when available
            - If you find specific courses, list them with their details
            - Be helpful and informative about Next Level Education's offerings
            - Keep responses informative and detailed (aim for 200-250 words)

            Question: {query_str}
            Answer: """
        )

        # Create a query engine with better configuration
        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=self.retriever,
            llm=self.llm,
            response_mode=ResponseMode.COMPACT,
            text_qa_template=course_prompt,
            similarity_top_k=3,  # Reduced from 5 for faster responses
        )

        logger.info("Server initialized successfully")

    def query(self, query: str, session_id: str = None) -> Dict[str, Any]:
        """Process a query"""
        try:
            logger.info(f"Processing query: {query[:100]}...")

            # Get query engine response
            response = self.query_engine.query(query)

            return {
                "response": str(response),
                "session_id": session_id,
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Query processing error: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "session_id": session_id,
                "status": "error",
                "error": str(e),
            }

    def chat(
        self, message: str, session_id: str = None, chat_history: List[Dict] = None
    ) -> Dict[str, Any]:
        """Process a chat message"""
        try:
            logger.info(f"Processing chat: {message[:100]}...")

            # Use query engine for chat
            response = self.query_engine.query(message)

            return {
                "response": str(response),
                "session_id": session_id,
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Chat error: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "session_id": session_id,
                "status": "error",
                "error": str(e),
            }

    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics"""
        return {
            "workflow_status": "active",
            "sessions_count": len(self.sessions),
            "index_stats": self.index_builder.get_index_stats(),
        }
