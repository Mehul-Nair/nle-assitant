"""
Enhanced RAG system using LlamaIndex Server patterns
"""

from typing import List, Dict, Any, Optional
import logging
from llama_index.core.workflow import Workflow, step, Event
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.core.schema import Document

from config.settings import settings
from config.prompts import SYSTEM_PROMPT
from src.indexing.vector_store import VectorIndexBuilder, DomainValidator

logger = logging.getLogger(__name__)


class NextLevelRAGWorkflow(Workflow):
    """
    Main RAG workflow following create-llama patterns
    """

    def __init__(self):
        super().__init__()
        self.index_builder = VectorIndexBuilder()
        self.agent = None
        self.retriever = None

    def initialize(self):
        """Initialize the workflow components"""
        logger.info("Initializing Next Level RAG Workflow...")

        # Build index
        self.index = self.index_builder.build_index()
        self.retriever = self.index_builder.get_retriever()

        # Create agent with tools
        tools = self._create_tools()
        self.agent = ReActAgent.from_tools(
            tools=tools,
            llm=self.index_builder.embed_model,
            verbose=True,
            system_prompt=SYSTEM_PROMPT,
        )

        logger.info("Workflow initialized successfully")

    def _create_tools(self) -> List[FunctionTool]:
        """Create tools following create-llama patterns"""

        def search_documents(query: str) -> str:
            """Search for relevant documents from nextleveled.com"""
            try:
                results = self.retriever.retrieve(query)
                results = DomainValidator.validate_query_results(results)

                if not results:
                    return (
                        "No relevant information found in our nextleveled.com content."
                    )

                # Format results similar to create-llama
                formatted_results = []
                for i, node in enumerate(results[:3]):
                    metadata = node.node.metadata
                    formatted_results.append(
                        f"""
Document {i+1}:
Title: {metadata.get('title', 'N/A')}
Type: {metadata.get('document_type', 'N/A')}
URL: {metadata.get('url', 'N/A')}
Content: {node.node.text[:400]}...
Relevance: {node.score:.3f}
"""
                    )

                return "\n".join(formatted_results)

            except Exception as e:
                logger.error(f"Search error: {e}")
                return "Error searching documents."

        def get_course_info(query: str) -> str:
            """Get specific course information"""
            try:
                # Enhanced course search
                course_query = f"course training education SAFE {query}"
                results = self.retriever.retrieve(course_query)
                results = DomainValidator.validate_query_results(results)

                # Filter for courses
                courses = [
                    r
                    for r in results
                    if r.node.metadata.get("document_type") == "course"
                ]

                if not courses:
                    return "No course information found."

                course_info = []
                for course in courses[:2]:
                    meta = course.node.metadata
                    course_info.append(
                        f"""
Course: {meta.get('title', 'N/A')}
Price: ${meta.get('price', 'N/A')}
Format: {meta.get('format', 'N/A')}
Duration: {meta.get('duration', 'N/A')} minutes
NMLS ID: {meta.get('nmls_id', 'N/A')}
URL: {meta.get('url', 'N/A')}
"""
                    )

                return "\n".join(course_info)

            except Exception as e:
                logger.error(f"Course search error: {e}")
                return "Error retrieving course information."

        def get_blog_content(query: str) -> str:
            """Get blog posts and articles"""
            try:
                results = self.retriever.retrieve(query)
                results = DomainValidator.validate_query_results(results)

                # Filter for blog posts
                blogs = [
                    r
                    for r in results
                    if r.node.metadata.get("document_type") == "blog_post"
                ]

                if not blogs:
                    return "No blog content found."

                blog_info = []
                for blog in blogs[:2]:
                    meta = blog.node.metadata
                    blog_info.append(
                        f"""
Article: {meta.get('title', 'N/A')}
Date: {meta.get('date', 'N/A')}
Topics: {', '.join(meta.get('topics', []))}
URL: {meta.get('url', 'N/A')}
Excerpt: {blog.node.text[:300]}...
"""
                    )

                return "\n".join(blog_info)

            except Exception as e:
                logger.error(f"Blog search error: {e}")
                return "Error retrieving blog content."

        # Create tools
        search_tool = FunctionTool.from_defaults(fn=search_documents)
        course_tool = FunctionTool.from_defaults(fn=get_course_info)
        blog_tool = FunctionTool.from_defaults(fn=get_blog_content)

        return [search_tool, course_tool, blog_tool]

    @step
    def process_query(self, ev: Event) -> Dict[str, Any]:
        """Process a user query"""
        try:
            query = ev.payload.get("query", "")
            session_id = ev.payload.get("session_id")

            logger.info(f"Processing query: {query[:100]}...")

            # Get agent response
            response = self.agent.query(query)

            return {
                "response": str(response),
                "session_id": session_id,
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Query processing error: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "session_id": ev.payload.get("session_id"),
                "status": "error",
                "error": str(e),
            }

    @step
    def chat_with_context(self, ev: Event) -> Dict[str, Any]:
        """Chat with conversation context"""
        try:
            message = ev.payload.get("message", "")
            chat_history = ev.payload.get("chat_history", [])
            session_id = ev.payload.get("session_id")

            # Convert chat history to agent format
            if chat_history:
                # This would be handled by the agent's memory system
                pass

            response = self.agent.chat(message)

            return {
                "response": str(response),
                "session_id": session_id,
                "status": "success",
            }

        except Exception as e:
            logger.error(f"Chat error: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "session_id": ev.payload.get("session_id"),
                "status": "error",
                "error": str(e),
            }


class NextLevelRAGServer:
    """
    Server class following create-llama patterns
    """

    def __init__(self):
        self.workflow = NextLevelRAGWorkflow()
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def initialize(self):
        """Initialize the server"""
        logger.info("Initializing Next Level RAG Server...")
        self.workflow.initialize()
        logger.info("Server initialized successfully")

    def query(self, query: str, session_id: str = None) -> Dict[str, Any]:
        """Process a query"""
        event = Event(payload={"query": query, "session_id": session_id})

        result = self.workflow.process_query(event)
        return result

    def chat(
        self, message: str, session_id: str = None, chat_history: List[Dict] = None
    ) -> Dict[str, Any]:
        """Process a chat message"""
        event = Event(
            payload={
                "message": message,
                "session_id": session_id,
                "chat_history": chat_history or [],
            }
        )

        result = self.workflow.chat_with_context(event)
        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics"""
        return {
            "workflow_status": "active",
            "sessions_count": len(self.sessions),
            "index_stats": self.workflow.index_builder.get_index_stats(),
        }
