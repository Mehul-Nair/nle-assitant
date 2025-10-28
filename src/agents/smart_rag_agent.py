"""
Smart RAG Agent with Intent-Based Routing
Optimized for speed: Intent classification → Retrieval → Response
"""

from typing import Dict, Any, Optional, List
import logging
from llama_index.llms.openai import OpenAI
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.prompts import PromptTemplate

from config.settings import settings
from config.intent_classifier import IntentClassifier
from src.indexing.vector_store import VectorIndexBuilder
from config.prompts import SYSTEM_PROMPT
from src.agents.course_catalog_handler import CourseCatalogHandler

logger = logging.getLogger(__name__)


class SmartRAGAgent:
    """
    Intelligent RAG agent with automatic intent classification and routing
    Ultra-fast for simple queries, comprehensive for complex queries
    """

    def __init__(self):
        """Initialize the smart RAG agent"""
        self.intent_classifier = IntentClassifier()
        self.index_builder = VectorIndexBuilder()
        self.index = None
        self.retriever = None

        # Response LLM
        self.response_llm = OpenAI(
            model="gpt-4o-mini",
            temperature=0.1,
            max_tokens=800,  # Higher default to prevent cutoffs
            system_prompt=SYSTEM_PROMPT,
            timeout=30.0,
        )

        self.content_handler = None
        self.agent_handler = None
        self.catalog_handler = CourseCatalogHandler()

    def initialize(self) -> None:
        """Initialize the agent"""
        logger.info("Initializing Smart RAG Agent...")

        # Load index
        try:
            self.index = self.index_builder.build_index(fail_if_no_index=True)
            self.retriever = self.index_builder.get_retriever(fail_if_no_index=True)
            logger.info("✅ Index loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load index: {e}")
            raise Exception("No indices found. Please build indices first.")

        # Initialize content handler (simple retrieval + synthesis)
        self._initialize_content_handler()

        # Initialize agent handler (for complex queries) - load on startup
        self._initialize_agent_handler()

        logger.info("Smart RAG Agent initialized")

    def _is_response_cutoff(self, response_text: str, expected_tokens: int) -> bool:
        """
        Comprehensive cutoff detection

        Checks for:
        1. Ellipsis (...)
        2. Ends mid-sentence (no punctuation)
        3. Abnormally short response (less than 30% of expected)
        4. Truncated look (last sentence incomplete)
        """
        if not response_text:
            return True

        # Check for ellipsis or cutoff indicators
        if response_text.endswith("...") or response_text.endswith("…"):
            return True

        # Check if doesn't end with proper punctuation
        if len(response_text) > 5 and response_text[-1] not in ".!?;":
            # Check if last word looks incomplete
            last_words = response_text.split()[-3:]
            last_word = last_words[-1] if last_words else ""
            # If last word doesn't end properly, might be cutoff
            if (
                last_word
                and not last_word[-1].isalnum()
                and last_word[-1] not in ".!?;,"
            ):
                return True
            # If ends mid-sentence without punctuation
            if any(char in last_word for char in ",;:") and len(last_words) < 2:
                return True

        # Check if response is abnormally short
        # Expected response should be at least 30% of expected tokens
        word_count = len(response_text.split())
        min_expected_words = max(3, int(expected_tokens * 0.3))
        if word_count < min_expected_words:
            logger.info(
                f"Response too short: {word_count} words (expected {min_expected_words})"
            )
            return True

        # Check if response ends abruptly (no space, incomplete)
        # This catches responses that hit token limit mid-word
        if len(response_text) > 10 and response_text[-3:] not in [
            ". ",
            "! ",
            "? ",
            ".",
            "!",
            "?",
        ]:
            last_chars = response_text[-5:]
            # If ends mid-word (no space and no punctuation)
            if " " not in last_chars:
                return True

        return False

    def _initialize_content_handler(self):
        """Initialize content retrieval handler"""
        # Simple placeholder prompt - will be overridden dynamically per request
        content_prompt = PromptTemplate(
            """Answer the question based on the context in one paragraph:

Context: {context_str}
        
Question: {query_str}

Answer:"""
        )

        self.content_handler = RetrieverQueryEngine.from_args(
            retriever=self.retriever,
            llm=self.response_llm,
            response_mode=ResponseMode.COMPACT,
            text_qa_template=content_prompt,
            similarity_top_k=3,
        )

    def _initialize_agent_handler(self):
        """Initialize agent handler for complex queries"""
        try:
            from src.agents.rag_agent import NextLevelRAGAgent

            logger.info("Initializing ReActAgent handler...")
            self.agent_handler = NextLevelRAGAgent()
            self.agent_handler.initialize()
            logger.info("✅ ReActAgent handler initialized successfully")
        except Exception as e:
            logger.warning(f"⚠️  Failed to initialize ReActAgent handler: {e}")
            logger.warning(
                "Complex queries requiring ReActAgent will fall back to content handler"
            )
            self.agent_handler = None

    async def chat(
        self, message: str, chat_history: List[Dict[str, str]] = None
    ) -> str:
        """
        Process chat message with intelligent routing

        Pipeline:
        1. Classify intent (gpt-3.5-turbo, ~800ms)
        2. Route to appropriate handler
        3. Generate response (400-3400ms)

        Total: 1200-4200ms (all under 5 seconds)
        """
        try:
            import time

            # Step 1: Classify intent (ultra-fast with conversation context)
            classify_start = time.time()
            classification = await self.intent_classifier.classify(
                message, conversation_context=chat_history
            )
            classify_time = time.time() - classify_start

            # Sanity check: ensure handler matches intent
            if (
                classification.get("intent") == "catalog_query"
                and classification.get("handler") != "catalog"
            ):
                logger.warning(
                    f"Fixing incorrect handler for catalog_query: {classification.get('handler')} -> catalog"
                )
                classification["handler"] = "catalog"

            logger.info(
                f"[TIMING] ⏱️  Intent classification: {classify_time:.3f}s | Intent: {classification['intent']}, Handler: {classification['handler']}"
            )

            # Step 2: Route to handler based on classification

            # Extract filtered query for mixed intents (domain-relevant part only)
            filtered_query = classification.get("filtered_query") or message
            # Ensure filtered_query is always a non-empty string
            if not filtered_query or not isinstance(filtered_query, str):
                filtered_query = message
            logger.info(f"Using filtered query for retrieval: {filtered_query}")

            # Route course details explicitly before generic catalog handling
            if classification.get("intent") == "course_detail":
                return await self._handle_course_detail(message, classification)

            # Handle catalog queries (catalog_query intent only)
            if classification.get("intent") == "catalog_query":
                return await self._handle_catalog(message, classification)

            # Handle simple queries (greeting, identity, off_topic) with skip_rag
            if classification.get("skip_rag", False):
                logger.info("Skipping RAG - using reply from classification")
                reply = classification.get(
                    "reply", "I'm here to help with mortgage education."
                )
                if not reply or len(reply.strip()) < 3:
                    # Fallback if LLM didn't generate proper reply
                    logger.warning(
                        "No proper reply in classification, falling back to handler"
                    )
                    if classification["handler"] == "simple":
                        return await self._handle_simple(message, classification)
                return reply

            # Course detail routing from classifier
            if classification.get("intent") == "course_detail":
                return await self._handle_course_detail(message, classification)

            # Handle content queries (content, agent handlers)
            if classification["handler"] == "content":
                return await self._handle_content(
                    filtered_query, message, classification
                )
            elif classification["handler"] == "agent":
                return await self._handle_complex(
                    filtered_query, message, classification
                )
            else:
                # Fallback to content handler
                return await self._handle_content(
                    filtered_query, message, classification
                )

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return self._json_payload(
                "I apologize, but I encountered an error. Please try again."
            )

    async def _handle_simple(self, query: str, classification: Dict[str, Any]) -> str:
        """
        Handle simple queries (greeting, identity, off-topic)
        NO retrieval, direct LLM response
        Expected time: ~400ms

        ALL prompting logic is dynamic based on LLM classification
        """
        logger.info("Handling simple query - no retrieval")

        # Add buffer to max_tokens to ensure complete responses
        base_tokens = classification.get("max_tokens", 100)
        self.response_llm.max_tokens = base_tokens + 50  # Safety buffer

        # Dynamic prompt with explicit completion instruction
        prompt = f"""User query: "{query}"

Provide a complete, appropriate response as the helpful assistant for Next Level Education, a mortgage industry education provider specializing in SAFE Act training and NMLS continuing education courses.

Be natural, helpful, and concise. Match your response length to the query complexity.

IMPORTANT: Complete your full thought - do not cut off mid-sentence.

Respond:"""

        response = self.response_llm.complete(prompt)
        response_text = str(response).strip()

        return self._json_payload(response_text)

    async def _handle_content(
        self, query: str, original_query: str, classification: Dict[str, Any]
    ) -> str:
        """
        Handle content queries
        Retrieval + synthesis
        Expected time: ~1800ms

        query: Filtered query for retrieval (domain-relevant part only for mixed intents)
        original_query: Full original query for context in response generation

        Dynamic retrieval scope based on LLM's complexity assessment
        """
        logger.info("Handling content query - retrieval + synthesis")

        # Check if query is asking for details about a specific course
        course_details = self._extract_course_details(query)
        if course_details:
            return course_details

        # Fixed word and token targets - calculate tokens from words
        target_words = 200
        # Convert words to tokens: words / 0.75 = tokens, add 20% buffer
        calculated_tokens = int(target_words / 0.75 * 1.5)
        self.response_llm.max_tokens = calculated_tokens  # ~320 tokens for 200 words

        # Adapt answer style from classifier instead of heuristics
        answer_style = classification.get("answer_style", "overview")

        if answer_style == "factual":
            prompt_text = f"""Extract the specific factual information requested. Maximum {target_words} words.

CRITICAL: The user is asking for our organization's specific information (website, email, phone, address). Extract the exact value from the context and provide a direct, one-line factual answer. Do NOT provide generic definitions or explanations.

Examples:
- If asked for website: "Our website is https://nextleveled.com"
- If asked for email: "You can contact us at support@nextleveled.com"
- If asked for phone: "Our phone number is 615-899-5343"

Context: {{context_str}}
        
Question: {{query_str}}

Answer (direct factual response, max {target_words} words):"""
        elif answer_style == "definition":
            prompt_text = f"""Provide a precise definition and brief explanation. Maximum {target_words} words.

CRITICAL STYLE:
- Start with a one-sentence definition of the term.
- Then list 3-5 key points that clarify scope, who it applies to, and any regulatory anchor.
- Do NOT provide step-by-step licensing instructions unless explicitly asked.
- Avoid action checklists and application steps.

IMPORTANT: If the user's query contains out-of-domain topics (math, sports, weather, etc.), IGNORE those parts and ONLY answer the mortgage licensing question.

SMART FALLBACK: If the context doesn't provide enough information to fully answer the question, acknowledge this and offer to show available courses on the topic instead.

Context: {{context_str}}

Question: {{query_str}}

Answer (definition + key points, max {target_words} words):"""
        elif answer_style == "steps":
            prompt_text = f"""Provide clear, ordered steps with brief rationale. Maximum {target_words} words.

CRITICAL STYLE:
- Start with a one-sentence summary of the process.
- Then provide 5-8 concise steps.
- Keep it specific to the user's query; avoid unrelated details.

Context: {{context_str}}

Question: {{query_str}}

Answer (numbered steps, max {target_words} words):"""
        else:
            # General comprehensive answer
            prompt_text = f"""Based on the following context, answer the question comprehensively. Maximum {target_words} words. You may use bullet points or paragraphs as appropriate.

IMPORTANT: If the user's query contains out-of-domain topics (math, sports, weather, etc.), IGNORE those parts and ONLY answer the mortgage licensing question. Focus solely on providing helpful information from the domain.

SMART FALLBACK: If the context doesn't provide enough information to fully answer the question, acknowledge this honestly and offer to show available courses on the topic instead. Example: \"I don't have detailed information about [topic] in my knowledge base, but I can show you our available courses on this subject. Would you like me to list them?\"

FACTUAL ORG ATTRIBUTES (CRITICAL): If the question asks for our organization's website URL, email, phone, or address, extract the exact value from the context and answer with that value (optionally with a one-line label). Do NOT define generic concepts like what a link is. If not present in the context, say you don't see it in your materials and suggest the Contact page.

Context: {{context_str}}
        
Question: {{query_str}}

Answer (max {target_words} words):"""

        logger.info(f"[PROMPT TEMPLATE] {prompt_text[:150]}...")

        dynamic_prompt = PromptTemplate(prompt_text)

        # Update the content handler's prompt dynamically
        # Access the response synthesizer and update its template
        if hasattr(self.content_handler, "_response_synthesizer"):
            self.content_handler._response_synthesizer._text_qa_template = (
                dynamic_prompt
            )
        if hasattr(self.content_handler, "_synthesizer"):
            self.content_handler._synthesizer._text_qa_template = dynamic_prompt
        # Also try direct update as fallback
        self.content_handler._text_qa_template = dynamic_prompt

        # Dynamically adjust retrieval scope based on complexity
        complexity = classification.get("complexity", "medium")
        if complexity == "simple":
            self.content_handler.retriever.similarity_top_k = 5
        elif complexity == "medium":
            self.content_handler.retriever.similarity_top_k = 5
        else:  # complex
            self.content_handler.retriever.similarity_top_k = 5

        # Recreate query engine with fresh template to ensure it's used
        from llama_index.core.query_engine import RetrieverQueryEngine
        from llama_index.core.response_synthesizers import ResponseMode

        fresh_handler = RetrieverQueryEngine.from_args(
            retriever=self.retriever,
            llm=self.response_llm,
            response_mode=ResponseMode.COMPACT,
            text_qa_template=dynamic_prompt,
            similarity_top_k=(3 if classification.get("complexity") == "simple" else 5),
        )

        # Get response from fresh handler
        response = fresh_handler.query(query)
        response_text = str(response).strip()

        # Log actual token allocation for debugging
        logger.info(f"Allocated max_tokens: {self.response_llm.max_tokens}")

        return self._json_payload(response_text)

    async def _handle_complex(
        self, query: str, original_query: str, classification: Dict[str, Any]
    ) -> str:
        """
        Handle complex queries (multi-step reasoning)
        Uses ReActAgent with tools
        Expected time: ~3400ms

        query: Filtered query for retrieval (domain-relevant part only for mixed intents)
        original_query: Full original query for context in response generation
        """
        logger.info("Handling complex query - ReActAgent")

        # If ReActAgent is not available, fall back to content handler
        if self.agent_handler is None:
            logger.warning("ReActAgent not available, falling back to content handler")
            return await self._handle_content(query, original_query, classification)

        # Set token limit with buffer for complex queries
        base_tokens = classification.get("max_tokens", 400)
        self.agent_handler.llm.max_tokens = int(base_tokens * 1.25)

        # Use agent handler for complex queries with filtered query
        response = self.agent_handler.chat(query)
        response_text = str(response).strip()

        return self._json_payload(response_text)

    async def _handle_catalog(self, query: str, classification: Dict[str, Any]) -> str:
        """
        Handle catalog queries (course listings)
        Queries JSON database directly

        Args:
            query: User's query
            classification: Classification result with filters

        Returns:
            Formatted course list or detailed response
        """
        logger.info("Handling catalog query - CourseCatalogHandler")

        try:
            # Extract filters from classification
            filters = classification.get("filters") or {}
            logger.info(f"Filters extracted: {filters}")

            # Determine format style using answer_style when available
            answer_style = classification.get("answer_style")
            if answer_style in ["definition", "steps"]:
                format_style = "detailed"
            elif answer_style == "overview":
                format_style = "list"
            else:
                query_lower = query.lower()
                format_style = (
                    "list"
                    if any(k in query_lower for k in ["list", "show"])
                    else "detailed"
                )

            # Query the catalog with filters
            matching_courses = self.catalog_handler.query(filters)

            # Build cards payload and text response
            cards_payload = self.catalog_handler.build_course_cards(matching_courses)
            response_text = self.catalog_handler.format_course_list(
                matching_courses, format_style
            )

            logger.info(f"Catalog query returned {len(matching_courses)} courses")

            # Ensure response is always a string
            if not response_text or response_text is None:
                response_text = "I couldn't find any courses matching your criteria. Please try asking about available courses."

            # Always return JSON payload (text + cards)
            return self._json_payload(response_text, cards_payload)

        except Exception as e:
            logger.error(f"Error handling catalog query: {e}")
            import traceback

            traceback.print_exc()
            return self._json_payload(
                "I apologize, but I encountered an error while searching for courses. Please try again."
            )

    async def _handle_course_detail(
        self, query: str, classification: Dict[str, Any]
    ) -> str:
        """Handle course_detail intent using catalog lookup"""
        try:
            course_name = classification.get("course_name") or query
            if not isinstance(course_name, str):
                course_name = str(course_name)

            # Exact/contains lookup
            course = self.catalog_handler.get_course_by_name(course_name)
            if course:
                text = self.catalog_handler.format_course_details(course)
                cards = self.catalog_handler.build_course_cards([course])
                return self._json_payload(text, cards)

            # Fallback: show likely matches
            matches = self.catalog_handler.search_courses_by_name(course_name)
            if matches:
                lines = [f"I found {len(matches)} close matches:"]
                for i, c in enumerate(matches[:5], 1):
                    name = c.get("name", "Unnamed")
                    price = c.get("price", "N/A")
                    lines.append(f"{i}. {name} (${price})")
                lines.append("\nPlease tell me which one you want details for.")
                return self._json_payload("\n".join(lines), [])

            return self._json_payload(
                "I couldn't find that course. Could you share the exact course name?",
                [],
            )
        except Exception as e:
            logger.error(f"Error handling course detail: {e}")
            return self._json_payload(
                "I ran into an issue fetching that course's details. Please try again."
            )

    def _extract_course_details(self, query: str) -> Optional[str]:
        """
        Check if query is asking for details about a specific course
        If course name is mentioned, search catalog and return details
        Returns None if not a course-specific query
        """
        # Check if query has indicators of asking for course details
        detail_indicators = [
            "details",
            "tell me about",
            "what is",
            "describe",
            "information about",
        ]
        has_detail_intent = any(
            indicator in query.lower() for indicator in detail_indicators
        )

        if not has_detail_intent:
            return None

        # Search catalog for matching course
        matching_courses = self.catalog_handler.query({})

        # Find best matching course by name
        query_lower = query.lower()
        scored_courses = []

        for course in matching_courses:
            course_name = course.get("name", "")
            score = 0

            # Check if any words from course name appear in query
            course_words = set(course_name.lower().split())
            query_words = set(query_lower.split())

            # Common words to ignore
            common_words = {
                "the",
                "a",
                "an",
                "for",
                "in",
                "on",
                "at",
                "to",
                "do",
                "you",
                "have",
                "any",
                "about",
                "details",
                "give",
                "me",
                "tell",
                "more",
                "is",
                "what",
                "can",
            }
            course_words -= common_words
            query_words -= common_words

            # Calculate match score
            matches = course_words.intersection(query_words)
            if matches:
                score = len(matches)
                # Boost if course name contains query words or vice versa
                if any(
                    word in course_name.lower() for word in query_words if len(word) > 3
                ):
                    score += 2

            if score > 0:
                scored_courses.append((score, course))

        if not scored_courses:
            return None

        # Sort by score and get best matches
        scored_courses.sort(reverse=True, key=lambda x: x[0])
        best_score = scored_courses[0][0]

        # Filter to top matches only
        top_matches = [
            course for score, course in scored_courses if score >= best_score - 1
        ]

        if len(top_matches) == 1:
            # Perfect match - return detailed info
            course = top_matches[0]
            return self.catalog_handler.format_course_details(course)
        elif len(top_matches) > 1:
            # Multiple matches - ask user to clarify
            return self._format_multiple_course_matches(top_matches, query)

        return None

    def _format_multiple_course_matches(self, courses: List[Dict], query: str) -> str:
        """Format response when multiple courses match"""
        lines = [f"I found multiple courses matching '{query}':"]
        lines.append("")

        for i, course in enumerate(courses[:5], 1):
            name = course.get("name", "Unnamed")
            price = course.get("price", "N/A")
            lines.append(f"{i}. {name} (${price})")

        lines.append("")
        lines.append(
            "Could you be more specific about which course you'd like details for?"
        )

        return "\n".join(lines)

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics"""
        return {
            "agent_type": "SmartRAGAgent with Intent Classification",
            "intent_model": "gpt-3.5-turbo",
            "response_model": "gpt-4o-mini",
            "embedding_model": settings.openai_embedding_model,
            "index_stats": (
                self.index_builder.get_index_stats() if self.index_builder else {}
            ),
        }

    def _json_payload(
        self, text: str, cards: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Return a consistent JSON payload string with text and cards list."""
        try:
            payload = {"text": text or "", "cards": cards or []}
            import json as _json

            return _json.dumps(payload)
        except Exception:
            # As a last resort, return minimal JSON with text only
            import json as _json

            return _json.dumps({"text": text or "", "cards": []})
