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
from src.memory.conversation_memory import ConversationMemory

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
        # Memory
        try:
            from config.settings import settings as _s

            self.memory = ConversationMemory() if _s.mem_enabled else None
        except Exception:
            self.memory = None
        self._current_session_id = "default"
        self._current_memory_summary = ""

    def initialize(self) -> None:
        """Initialize the agent"""
        logger.info("Initializing Smart RAG Agent...")

        # Load index
        try:
            self.index = self.index_builder.build_index(fail_if_no_index=True)
            if settings.use_llama_hybrid:
                logger.info(
                    "Initializing LlamaIndex hybrid retriever (BM25 + Vector + RRF)"
                )
                self.retriever = self.index_builder.get_hybrid_retriever(
                    fail_if_no_index=True
                )
            else:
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

    def _build_citations(
        self, source_nodes: Optional[List[Any]], max_items: int = 3
    ) -> List[Dict[str, str]]:
        """Extract compact citation metadata from source nodes."""
        citations: List[Dict[str, str]] = []
        try:
            if not source_nodes:
                return citations
            seen = set()
            for sn in source_nodes:
                node = getattr(sn, "node", None) or getattr(sn, "source_node", None)
                if not node:
                    continue
                meta = getattr(node, "metadata", {}) or {}
                url = meta.get("url") or ""
                title = (
                    meta.get("title")
                    or meta.get("page_name")
                    or meta.get("document_type")
                    or "Document"
                )
                key = (title, url)
                if key in seen:
                    continue
                seen.add(key)
                citations.append(
                    {
                        "title": str(title)[:120],
                        "url": str(url),
                        "document_type": str(meta.get("document_type", "")),
                        "page_name": str(meta.get("page_name", "")),
                    }
                )
                if len(citations) >= max_items:
                    break
        except Exception:
            pass
        return citations

    def _format_with_citations(
        self, text: str, citations: List[Dict[str, str]], concise: bool = False
    ) -> str:
        """Append a compact Sources section to the text."""
        if not citations:
            return text
        lines = []
        for i, c in enumerate(citations, 1):
            title = c.get("title") or "Document"
            url = c.get("url") or ""
            if url:
                lines.append(f"{i}. {title} — {url}")
            else:
                lines.append(f"{i}. {title}")
        suffix_header = "Sources:" if not concise else "Srcs:"
        return text + "\n\n" + suffix_header + "\n" + "\n".join(lines)

    def _compute_retrieval_conf(self, nodes: List[Any]) -> float:
        """Blend max similarity and margin into a 0..1 confidence for retrieval stability."""
        try:
            if not nodes:
                return 0.0
            scores = [float(getattr(n, "score", 0.0) or 0.0) for n in nodes]
            scores.sort(reverse=True)
            top = scores[0]
            margin = scores[0] - scores[1] if len(scores) > 1 else scores[0]
            max_norm = min(1.0, top / 0.6)
            margin_norm = min(1.0, margin / 0.2)
            return 0.6 * max_norm + 0.4 * margin_norm
        except Exception:
            return 0.0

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
        self,
        message: str,
        chat_history: List[Dict[str, str]] = None,
        session_id: str = "default",
        user_id: Optional[str] = None,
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

            # Attach session for memory
            self._current_session_id = session_id or "default"

            # Recall memory (summary + last turns + graph facts)
            memory_context = None
            if self.memory is not None:
                try:
                    mc = self.memory.recall(self._current_session_id, last_n_turns=4)
                    self._current_memory_summary = mc.summary or ""
                    memory_context = self._current_memory_summary
                except Exception:
                    memory_context = None

            # Persist user turn early (for crash safety)
            if self.memory is not None:
                try:
                    self.memory.append_user_turn(self._current_session_id, message)
                except Exception:
                    pass

            # Step 1: Classify intent (ultra-fast with conversation context)
            classify_start = time.time()
            classification = await self.intent_classifier.classify(
                message, conversation_context=memory_context or chat_history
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

            # Hard stop: skip retrieval for small-talk/identity/out-of-domain
            intent_label = (classification.get("intent") or "").lower()
            if intent_label in {
                "greeting",
                "identity",
                "off_topic",
                "chit_chat",
                "out_of_domain",
                "handoff",
                "unknown",
            }:
                logger.info(f"Bypassing retrieval for simple intent: {intent_label}")
                payload = await self._handle_simple(message, classification)
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Extract filtered query for mixed intents (domain-relevant part only)
            filtered_query = classification.get("filtered_query") or message
            # Ensure filtered_query is always a non-empty string
            if not filtered_query or not isinstance(filtered_query, str):
                filtered_query = message
            # Note: only log retrieval usage for content/agent paths

            # Route course details explicitly before generic catalog handling
            if classification.get("intent") == "course_detail":
                payload = await self._handle_course_detail(message, classification)
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Handle catalog queries (course catalog browsing)
            if classification.get("intent") in {"catalog_query", "course_catalog"}:
                payload = await self._handle_catalog(
                    message, classification, user_id=user_id
                )
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Handle metadata questions (structured data, no RAG needed)
            if classification.get("answer_style") == "metadata_info":
                payload = await self._handle_metadata_info(message, classification)
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Handle simple queries (greeting, identity, off_topic) with skip_rag
            if classification.get("skip_rag", False):
                logger.info("Skipping RAG - simple canned response")
                payload = await self._handle_simple(message, classification)
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Course detail routing from classifier
            if classification.get("intent") == "course_detail":
                payload = await self._handle_course_detail(message, classification)
                self._memory_append_assistant_from_payload(payload)
                return payload

            # Handle content queries (content, agent handlers)
            if classification["handler"] == "content":
                logger.info(f"Using filtered query for retrieval: {filtered_query}")
                payload = await self._handle_content(
                    filtered_query, message, classification
                )
                self._memory_append_assistant_from_payload(payload)
                return payload
            elif classification["handler"] == "agent":
                logger.info(f"Using filtered query for retrieval: {filtered_query}")
                payload = await self._handle_complex(
                    filtered_query, message, classification
                )
                self._memory_append_assistant_from_payload(payload)
                return payload
            else:
                # Fallback to content handler
                logger.info(f"Using filtered query for retrieval: {filtered_query}")
                payload = await self._handle_content(
                    filtered_query, message, classification
                )
                self._memory_append_assistant_from_payload(payload)
                return payload

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return self._json_payload(
                "I apologize, but I encountered an error. Please try again."
            )

    async def _handle_metadata_info(
        self, query: str, classification: Dict[str, Any]
    ) -> str:
        """
        Handle metadata questions - answer from structured data semantically
        NO hardcoded heuristics - uses LLM to understand query and available metadata

        These are questions about structured data like:
        - Course categories/types
        - Available formats
        - Course options/structure
        """
        logger.info(
            "Handling metadata question - answering from structured data using LLM"
        )

        # Gather available structured metadata
        available_categories = self.catalog_handler.get_available_categories()
        available_formats = ["Self Paced", "Webinar", "Classroom"]

        # Build metadata context for LLM
        metadata_context = f"""Available Course Categories:
{chr(10).join(f"- {cat}" for cat in available_categories) if available_categories else "No categories available"}

Available Course Formats:
{chr(10).join(f"- {fmt}" for fmt in available_formats)}
"""

        # Use LLM to semantically answer the query based on metadata
        metadata_prompt = f"""Answer the user's question about Next Level Education course metadata using ONLY the provided structured data.

Available Metadata:
{metadata_context}

User Question: {query}

Instructions:
- Answer directly and concisely based on the structured data provided
- If asking about categories/types, list the available categories
- If asking about formats, list the available formats
- Be helpful and natural in your response
- Maximum 150 words
- If the question can't be answered from the metadata, acknowledge that but offer to help with course listings instead

Answer:"""

        try:
            response = self.response_llm.complete(metadata_prompt)
            response_text = str(response).strip()
            # Append memory after response
            if self.memory is not None:
                try:
                    self.memory.append_assistant_turn(
                        self._current_session_id, response_text
                    )
                    self.memory.maybe_summarize(self._current_session_id)
                except Exception:
                    pass
            return self._json_payload(response_text)
        except Exception as e:
            logger.error(f"Error handling metadata question: {e}")
            # Fallback: return metadata as-is if LLM fails
            if available_categories:
                fallback = (
                    f"Next Level Education offers courses in these categories: "
                    f"{', '.join(available_categories)}. "
                    "Would you like to see courses in a specific category?"
                )
                return self._json_payload(fallback)
            return self._json_payload(
                "I apologize, but I encountered an error answering your question. Please try asking about specific courses instead."
            )

    async def _handle_simple(self, query: str, classification: Dict[str, Any]) -> str:
        """
        Handle simple queries (greeting, identity, off-topic)
        NO retrieval, fast canned response (skip LLM for latency)
        Expected time: ~400ms

        ALL prompting logic is dynamic based on LLM classification
        """
        logger.info("Handling simple query - canned response, skipping LLM")

        intent = (classification.get("intent") or "").lower()
        print("debug intent", intent)

        if intent in ("greeting", "chit_chat"):
            text = (
                "Hi! I'm the Next Level Education assistant. I can help with mortgage licensing, "
                "SAFE Act, NMLS, and our courses. How can I help today?"
            )
            return self._json_payload(text)

        if intent == "identity":
            text = (
                "I'm the AI assistant for Next Level Education. I help with mortgage industry topics "
                "(SAFE Act, NMLS, licensing) and information about our courses."
            )
            return self._json_payload(text)

        if intent == "off_topic":
            text = (
                "I'm an AI assistant for Next Level Education. I can help with mortgage industry topics—"
                "SAFE Act, NMLS, licensing—and with our courses. Try asking something in this domain."
            )
            return self._json_payload(text)

        # Fallback: minimal safe reply
        return self._json_payload(
            "I'm here to help with mortgage education. What would you like to know?"
        )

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

        # Adapt answer style from classifier instead of heuristics
        answer_style = classification.get("answer_style", "overview")

        # Check if query is asking for details about a specific course
        # BUT NOT if it's a specific_info query (asking for company details)
        # OR a definition query (asking what a concept means)
        if answer_style not in ["specific_info", "definition"]:
            course_details = self._extract_course_details(query)
            if course_details:
                return course_details

        # Compute blended confidence (router + retrieval) and adjust retrieval scope if low
        try:
            quick_ret = self.index.as_retriever(similarity_top_k=10).retrieve(query)
            retrieval_conf = self._compute_retrieval_conf(quick_ret)
            router_conf = float(classification.get("confidence", 0.5))
            final_conf = 0.6 * router_conf + 0.4 * retrieval_conf
            logger.info(
                f"Confidence blend → router={router_conf:.2f}, retrieval={retrieval_conf:.2f}, final={final_conf:.2f}"
            )
        except Exception:
            final_conf = float(classification.get("confidence", 0.5))

        # Router-driven retrieval plan (filters by source)
        retrieval_plan = classification.get("retrieval") or {}
        plan_filters = retrieval_plan.get("filters") or {}
        requested_sources = plan_filters.get("source") or []
        source_to_doc_type = {
            "site": "site_page",
            "blog": "blog_post",
            "products": "course",
        }
        allowed_doc_types = [
            source_to_doc_type[s] for s in requested_sources if s in source_to_doc_type
        ]
        try:
            logger.info(
                f"Router plan → sources={requested_sources} allowed_doc_types={allowed_doc_types} filtered_query='{retrieval_plan.get('query','')[:80]}'"
            )
        except Exception:
            pass

        # Let the LLM determine response length and format based on user's query
        # Pass original_query to prompt so LLM can respect user preferences semantically
        # Set high max_tokens to allow flexibility for detailed responses
        # LLM will naturally limit itself based on user's preferences expressed in query
        self.response_llm.max_tokens = (
            1200  # High limit to allow detailed responses when requested
        )

        if answer_style == "definition":
            prompt_text = f"""Provide a definition and explanation. The user wants to understand a concept, not find courses about it.

CRITICAL: Extract conceptual understanding from the context. Ignore course names, prices, schedules - focus on what the concept IS.

User's request: {original_query}

Answer the user's question exactly as they requested - respect their format, length, and detail preferences. Stay within the mortgage licensing domain.

Context: {{context_str}}

Question: {{query_str}}

Answer:"""
        elif answer_style == "steps":
            prompt_text = f"""Provide clear, ordered steps.

User's request: {original_query}

Answer the user's question exactly as they requested - respect their format, length, and detail preferences. Stay within the mortgage licensing domain.

Context: {{context_str}}

Question: {{query_str}}

Answer:"""
        elif answer_style == "specific_info":
            prompt_text = f"""Provide the specific information requested.

User's request: {original_query}

Answer the user's question exactly as they requested - respect their format, length, and detail preferences. Stay within the mortgage licensing domain.

Context: {{context_str}}

Question: {{query_str}}

Answer:"""
        else:
            # General comprehensive answer
            prompt_text = f"""Answer the user's question based on the context.

User's request: {original_query}

Answer the user's question exactly as they requested - respect their format (list, paragraph, detailed, brief, etc.), length, and detail preferences. Stay within the mortgage licensing domain.

IMPORTANT: If the user's query contains out-of-domain topics, IGNORE those parts and ONLY answer the mortgage licensing question.

If the context doesn't provide enough information, acknowledge this honestly and offer to show available courses on the topic instead.

Context: {{context_str}}
        
Question: {{query_str}}

Answer:"""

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

        # Dynamically adjust retrieval scope based on complexity, style and confidence
        complexity = classification.get("complexity", "medium")
        if answer_style == "specific_info":
            base_k = 3
        else:
            base_k = 3 if complexity == "simple" else 5
        # If confidence is low, widen a bit
        adjusted_k = (
            base_k if final_conf >= settings.router_min_confidence else max(base_k, 6)
        )
        try:
            self.content_handler.retriever.similarity_top_k = adjusted_k
        except Exception:
            pass

        # Recreate query engine with fresh template to ensure it's used
        from llama_index.core.query_engine import RetrieverQueryEngine
        from llama_index.core.response_synthesizers import ResponseMode

        # Build a filtered retriever if router specified sources and confidence is OK
        chosen_retriever = self.retriever
        try:
            intent_label = classification.get("intent", "").lower()
            # Fallback: exclude courses for company info queries if router didn't set filters
            if not allowed_doc_types and intent_label in {"site_content", "general_qa"}:
                # Company info queries should NOT include courses unless explicitly about courses
                allowed_doc_types = ["site_page", "blog_post"]
                logger.info(
                    f"Fallback: excluding courses for {intent_label} intent (sources={allowed_doc_types})"
                )

            if allowed_doc_types and final_conf >= settings.router_min_confidence:
                base_ret = self.index.as_retriever(similarity_top_k=max(adjusted_k, 8))

                class _FilteredRetriever:
                    def __init__(self, base, allowed_types):
                        self._base = base
                        self._allowed = set(allowed_types)

                    def retrieve(self, q: str):
                        nodes = self._base.retrieve(q)
                        filtered = [
                            n
                            for n in nodes
                            if (
                                n.node
                                and n.node.metadata.get("document_type")
                                in self._allowed
                            )
                        ]
                        return filtered or nodes

                chosen_retriever = _FilteredRetriever(base_ret, allowed_doc_types)
                logger.info(
                    f"Router filters applied → sources={requested_sources} doc_types={allowed_doc_types}"
                )
            elif final_conf < settings.router_min_confidence:
                # Low confidence fallback: broaden scope (ignore filters), slightly higher k handled above
                logger.info(
                    "Low confidence: using broad retrieval without router filters"
                )
                chosen_retriever = self.index.as_retriever(
                    similarity_top_k=max(adjusted_k, 8)
                )
        except Exception:
            chosen_retriever = self.retriever

        try:
            chosen_name = getattr(
                chosen_retriever, "__class__", type(chosen_retriever)
            ).__name__
            logger.info(f"Retriever chosen → {chosen_name} | k={adjusted_k}")
        except Exception:
            pass

        # Optional gated reranker
        node_postprocessors = []
        try:
            if settings.use_reranker and final_conf < settings.router_min_confidence:
                CE = None
                try:
                    # Try FlagEmbedding reranker (free) or RankGPT (uses existing OpenAI)
                    from llama_index.postprocessor.flag_embedding_reranker import (
                        FlagEmbeddingReranker as CE,
                    )
                except ImportError:
                    try:
                        from llama_index.postprocessor.rankgpt_rerank import (
                            RankGPTRerank as CE,
                        )
                    except ImportError:
                        CE = None

                if CE is not None:
                    try:
                        if "RankGPT" in CE.__name__:
                            # RankGPT uses OpenAI (reuses existing API key)
                            ce_rerank = CE(top_n=settings.reranker_top_n)
                        else:
                            # FlagEmbedding reranker (free)
                            ce_rerank = CE(
                                model=settings.reranker_model,
                                top_n=settings.reranker_top_n,
                            )

                        node_postprocessors.append(ce_rerank)
                        logger.info(
                            f"Gated reranker enabled: {CE.__name__}, top_n={settings.reranker_top_n}"
                        )
                    except Exception as e:
                        logger.warning(f"Failed to initialize reranker: {e}")
                else:
                    logger.warning(
                        "No compatible reranker found. Install: pip install FlagEmbedding or set USE_RERANKER=false"
                    )
        except Exception:
            pass

        fresh_handler = RetrieverQueryEngine.from_args(
            retriever=chosen_retriever,
            llm=self.response_llm,
            response_mode=ResponseMode.COMPACT,
            text_qa_template=dynamic_prompt,
            similarity_top_k=adjusted_k,
            node_postprocessors=node_postprocessors or None,
        )

        # Debug: Log what gets retrieved for definition queries
        if answer_style == "definition":
            debug_retriever = self.index.as_retriever(similarity_top_k=3)
            debug_results = debug_retriever.retrieve(query)
            logger.warning(f"🔍 DEFINITION QUERY RETRIEVAL DEBUG for '{query}':")
            for i, result in enumerate(debug_results, 1):
                node = result.node
                logger.warning(
                    f"  Result {i}: {node.metadata.get('document_type', 'N/A')} | {node.metadata.get('title', 'N/A')[:50]} | Score: {result.score:.3f}"
                )

        # Inject memory context into prompt by prefixing summary if available
        if getattr(self, "_current_memory_summary", None):
            memory_prefix = (
                f"Memory Context (summary): {self._current_memory_summary}\n\n"
            )
            try:
                # Prepend to template text
                dynamic_prompt.template = memory_prefix + dynamic_prompt.template
            except Exception:
                pass

        # Get response from fresh handler
        response = fresh_handler.query(query)
        response_text = str(response).strip()

        # Append citations based on retrieved source nodes
        try:
            source_nodes = getattr(response, "source_nodes", None)
            citations = self._build_citations(source_nodes)
            concise_citations = answer_style == "specific_info"
            response_text = self._format_with_citations(
                response_text, citations, concise=concise_citations
            )
            logger.info(
                f"Citations included → count={len(citations)} concise={concise_citations}"
            )
        except Exception:
            pass

        # Log actual token allocation for debugging
        logger.info(f"Allocated max_tokens: {self.response_llm.max_tokens}")

        # Append memory after response
        if self.memory is not None:
            try:
                self.memory.append_assistant_turn(
                    self._current_session_id, response_text
                )
                self.memory.maybe_summarize(self._current_session_id)
            except Exception:
                pass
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
        # Append memory after response
        if self.memory is not None:
            try:
                self.memory.append_assistant_turn(
                    self._current_session_id, response_text
                )
                self.memory.maybe_summarize(self._current_session_id)
            except Exception:
                pass
        return self._json_payload(response_text)

    async def _handle_catalog(
        self, query: str, classification: Dict[str, Any], user_id: Optional[str] = None
    ) -> str:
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

            # Upsert offered courses and constraints to graph memory
            try:
                if self.memory is not None and matching_courses:
                    self.memory.upsert_offers(
                        self._current_session_id, user_id, matching_courses
                    )
                    if filters:
                        if filters.get("max_price") is not None:
                            self.memory.upsert_constraint(
                                self._current_session_id,
                                "max_price",
                                filters.get("max_price"),
                            )
                        if filters.get("min_price") is not None:
                            self.memory.upsert_constraint(
                                self._current_session_id,
                                "min_price",
                                filters.get("min_price"),
                            )
                        if filters.get("format"):
                            self.memory.upsert_constraint(
                                self._current_session_id,
                                "format",
                                filters.get("format"),
                            )
                        if filters.get("state"):
                            self.memory.upsert_constraint(
                                self._current_session_id, "state", filters.get("state")
                            )
            except Exception:
                pass

            # Build cards payload and minimal text starter to avoid duplication with cards
            cards_payload = self.catalog_handler.build_course_cards(matching_courses)
            response_text = self.catalog_handler.format_catalog_starter(
                matching_courses, filters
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

    def _memory_append_assistant_from_payload(self, payload: str) -> None:
        if not self.memory:
            return
        try:
            import json as _json

            data = _json.loads(payload)
            text = data.get("text") or ""
            if text:
                self.memory.append_assistant_turn(self._current_session_id, text)
                self.memory.maybe_summarize(self._current_session_id)
        except Exception:
            pass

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
