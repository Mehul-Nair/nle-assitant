"""
Single intelligent RAG agent for Next Level Education
"""

from typing import List, Dict, Any, Optional
import logging
from llama_index.core.llms import LLM
from llama_index.llms.openai import OpenAI
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import BaseTool
from llama_index.core.schema import NodeWithScore
from llama_index.core.retrievers import BaseRetriever

from config.settings import settings
from config.prompts import SYSTEM_PROMPT, RESPONSE_GENERATION_PROMPT
from src.indexing.vector_store import VectorIndexBuilder, DomainValidator

logger = logging.getLogger(__name__)


class NextLevelRAGAgent:
    """Single intelligent RAG agent for Next Level Education"""

    def __init__(self):
        # Initialize LLM with guidance-based system prompt and balanced settings
        self.llm = OpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
            max_tokens=200,  # Balanced limit to allow appropriate responses
            system_prompt=SYSTEM_PROMPT,  # Guidance-based system prompt
        )

        # Initialize vector index
        self.index_builder = VectorIndexBuilder()
        self.index = None
        self.retriever = None

        # Initialize agent
        self.agent = None

    def initialize(self) -> None:
        """Initialize the agent with index and tools"""
        logger.info("Initializing Next Level RAG Agent...")

        # Load existing index (don't build new one)
        try:
            # Try to load without forcing rebuild
            self.index = self.index_builder.build_index(fail_if_no_index=False)
            self.retriever = self.index_builder.get_retriever(fail_if_no_index=False)
            logger.info("✅ Successfully loaded existing indices")
        except Exception as e:
            logger.error(f"❌ Failed to load existing indices: {e}")
            logger.warning("ReActAgent will use fallback mode")
            # Don't raise - let agent work without index
            self.index = None
            self.retriever = None

        # Create tools
        tools = self._create_tools()

        # Create ReActAgent with multiple approaches to limit response generation
        self.agent = ReActAgent(
            tools=tools,
            llm=self.llm,
            verbose=True,
            max_iterations=1,  # Limit iterations to prevent over-reasoning
            system_prompt=SYSTEM_PROMPT,  # Try system prompt again
        )

        logger.info("Agent initialized successfully")

    def _create_tools(self) -> List[BaseTool]:
        """Create tools for the agent"""
        from llama_index.core.tools import FunctionTool

        # Search tool
        def search_nextleveled_content(query: str) -> str:
            """Search for relevant content from nextleveled.com.

            STRICT USAGE RULES - ONLY USE FOR SPECIFIC CONTENT QUERIES:

            ✅ APPROPRIATE USAGE (use this tool):
            - "What courses do you offer for SAFE Act CE?"
            - "Tell me about mortgage regulations in California"
            - "What are your course prices?"
            - "What blog posts do you have about industry trends?"
            - "Tell me about your company services"
            - "What training programs do you offer?"

            ❌ FORBIDDEN USAGE (DO NOT use this tool):
            - Greetings: "hello", "hi", "good morning", "hey"
            - Identity: "who are you", "what do you do", "about yourself"
            - Off-topic: "weather", "sports", "news", "personal questions"
            - Vague: "I need help", "tell me something", "what can you do"

            CRITICAL: If the query is a greeting, identity, off-topic, or vague question,
            return immediately: "This query does not require content search."

            Only proceed with content retrieval for specific, detailed questions about
            Next Level Education's courses, blog content, or company information."""
            try:
                results = self.retriever.retrieve(query)
                # Filter by domain
                results = DomainValidator.validate_query_results(results)

                if not results:
                    return ERROR_MESSAGES["no_results"]

                # Format results
                formatted_results = []
                for i, node in enumerate(results[:5]):  # Top 5 results
                    metadata = node.node.metadata
                    formatted_results.append(
                        f"""
Result {i+1}:
Title: {metadata.get('title', 'N/A')}
Type: {metadata.get('document_type', 'N/A')}
URL: {metadata.get('url', 'N/A')}
Content: {node.node.text[:500]}...
Relevance Score: {node.score:.3f}
"""
                    )

                return "\n".join(formatted_results)

            except Exception as e:
                logger.error(f"Error in search: {e}")
                return ERROR_MESSAGES["no_results"]

        # Course search tool
        def search_courses(query: str) -> str:
            """Search specifically for course information.

            STRICT USAGE RULES - ONLY USE FOR COURSE-SPECIFIC QUERIES:

            ✅ APPROPRIATE USAGE (use this tool):
            - "What SAFE Act CE courses do you offer?"
            - "Tell me about your mortgage training programs"
            - "What are your course prices and formats?"
            - "Do you have state-specific mortgage law courses?"
            - "What courses are available for new MLOs?"

            ❌ FORBIDDEN USAGE (DO NOT use this tool):
            - Greetings: "hello", "hi", "good morning"
            - Identity: "who are you", "what do you do"
            - Off-topic: "weather", "sports", "news"
            - Vague: "I need help", "tell me something"
            - General questions not specifically about courses

            CRITICAL: If the query is not specifically about courses, training, or education,
            return immediately: "This query does not require course search."

            Only proceed with course search for specific questions about Next Level Education's
            training programs, course offerings, pricing, or educational content."""
            try:
                # Add course-specific keywords to query
                course_query = f"course training education {query}"
                results = self.retriever.retrieve(course_query)
                results = DomainValidator.validate_query_results(results)

                # Filter for course-related content
                course_results = [
                    r
                    for r in results
                    if r.node.metadata.get("document_type") == "course"
                ]

                if not course_results:
                    return "No course information found for your query."

                formatted_results = []
                for i, node in enumerate(course_results[:3]):
                    metadata = node.node.metadata
                    formatted_results.append(
                        f"""
Course {i+1}:
Name: {metadata.get('title', 'N/A')}
Price: ${metadata.get('price', 'N/A')}
Format: {metadata.get('format', 'N/A')}
Duration: {metadata.get('duration', 'N/A')} minutes
NMLS ID: {metadata.get('nmls_id', 'N/A')}
URL: {metadata.get('url', 'N/A')}
"""
                    )

                return "\n".join(formatted_results)

            except Exception as e:
                logger.error(f"Error in course search: {e}")
                return "Error searching for courses."

        # Blog search tool
        def search_blog_content(query: str) -> str:
            """Search specifically for blog posts and articles.

            STRICT USAGE RULES - ONLY USE FOR BLOG-SPECIFIC QUERIES:

            ✅ APPROPRIATE USAGE (use this tool):
            - "What blog posts do you have about mortgage industry trends?"
            - "Tell me about your articles on MLO tips"
            - "Do you have content about regulatory updates?"
            - "What insights do you have about the mortgage market?"
            - "What blog content covers industry news?"

            ❌ FORBIDDEN USAGE (DO NOT use this tool):
            - Greetings: "hello", "hi", "good morning"
            - Identity: "who are you", "what do you do"
            - Off-topic: "weather", "sports", "news"
            - Vague: "I need help", "tell me something"
            - General questions not specifically about blog content

            CRITICAL: If the query is not specifically about blog posts, articles, or content,
            return immediately: "This query does not require blog search."

            Only proceed with blog search for specific questions about Next Level Education's
            blog posts, articles, industry insights, or content offerings."""
            try:
                results = self.retriever.retrieve(query)
                results = DomainValidator.validate_query_results(results)

                # Filter for blog content
                blog_results = [
                    r
                    for r in results
                    if r.node.metadata.get("document_type") == "blog_post"
                ]

                if not blog_results:
                    return "No blog content found for your query."

                formatted_results = []
                for i, node in enumerate(blog_results[:3]):
                    metadata = node.node.metadata
                    formatted_results.append(
                        f"""
Article {i+1}:
Title: {metadata.get('title', 'N/A')}
Date: {metadata.get('date', 'N/A')}
Topics: {', '.join(metadata.get('topics', []))}
URL: {metadata.get('url', 'N/A')}
Excerpt: {node.node.text[:300]}...
"""
                    )

                return "\n".join(formatted_results)

            except Exception as e:
                logger.error(f"Error in blog search: {e}")
                return "Error searching for blog content."

        # Create tool objects with restrictive descriptions
        search_tool = FunctionTool.from_defaults(
            fn=search_nextleveled_content,
            name="search_content",
            description="STRICT USAGE: Only use for specific content queries about courses, blog posts, or company information. DO NOT use for greetings, identity questions, or off-topic queries.",
        )
        course_tool = FunctionTool.from_defaults(
            fn=search_courses,
            name="search_courses",
            description="STRICT USAGE: Only use for specific course-related queries (pricing, details, formats). DO NOT use for greetings, identity questions, or off-topic queries.",
        )
        blog_tool = FunctionTool.from_defaults(
            fn=search_blog_content,
            name="search_blog",
            description="STRICT USAGE: Only use for specific blog content queries. DO NOT use for greetings, identity questions, or off-topic queries.",
        )

        return [search_tool, course_tool, blog_tool]

    def chat(self, message: str, chat_history: List[Dict[str, str]] = None) -> str:
        """Chat with the agent using ReActAgent with response limiting"""
        if not self.agent:
            self.initialize()

        try:
            # Handle chat history if provided
            if chat_history:
                # Convert chat history to agent format
                for turn in chat_history:
                    if turn.get("role") == "user":
                        # This would be handled by the agent's memory
                        pass

            # Get response from ReActAgent
            response = self.agent.run(message)
            return str(response)

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return "I apologize, but I encountered an error. Please try again."

    def query(self, query: str) -> str:
        """Query the agent without chat history"""
        if not self.agent:
            self.initialize()

        try:
            response = self.agent.query(query)
            return str(response)

        except Exception as e:
            logger.error(f"Error in query: {e}")
            return "I apologize, but I encountered an error. Please try again."

    def get_agent_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent"""
        stats = {
            "agent_type": "ReActAgent",
            "llm_model": settings.openai_model,
            "embedding_model": settings.openai_embedding_model,
            "tools_count": len(self._create_tools()) if self.agent else 0,
            "index_stats": (
                self.index_builder.get_index_stats() if self.index_builder else {}
            ),
        }

        return stats
