"""
Ultra-Fast Intent Classifier using gpt-5-nano
Single-shot classification with structured output - NO round-robin
"""

from typing import Dict, Any, Optional, List
from llama_index.llms.openai import OpenAI
import json
import logging

logger = logging.getLogger(__name__)


class IntentClassifier:
    """Ultra-fast intent classification - single LLM call, no round-robin, no hardcoding"""

    # Optimized prompt for speed and quality
    CLASSIFICATION_PROMPT = """You are a classifier. Your domain is ONLY mortgage licensing topics.

CRITICAL: Classify by SEMANTIC INTENT, not surface keywords. Think about what the user wants to DO.

STEP 1 - COMPANY INFO CHECK (HIGHEST PRIORITY):
If user wants our organization's contact information (website, email, phone, address):
→ ALWAYS use: answer_style: "factual", max_tokens: 50
Examples: "what is your website", "how do I contact you", "what's your email"

KEY PRINCIPLES FOR INTENT DETECTION:

1. INTENT PHRASES - Focus on the ACTION words that reveal intent:
   - Explanation/Details intent: "what are", "what is", "explain", "tell me about", "give details", "tell me more", "describe"
   - Catalog browse intent: "list", "show", "available", "do you have", "offer", "what options"
   - Discovery intent: "find", "look for", "search for" (catalog if about courses, content if about topics)

2. SEMANTIC STRUCTURE MATTERS:
   - If query starts with explanation phrases → content_simple (user wants to LEARN/DETAILS)
   - If query contains browse/discovery phrases → catalog_query (user wants to SEE options)
   - If query mentions SPECIFIC course name from conversation → content_simple (wants DETAILS about that course)
   
3. CONTEXT DETERMINATION:
   - Ask yourself: "Does this user want INFORMATION/DETAILS or to BROWSE/SEARCH?"
   - Information/Details = "I want to understand what X is" or "give me details about X" → content_simple
   - Browsing/Searching = "I want to see what X you offer" → catalog_query

4. CONVERSATIONAL FOLLOW-UPS:
   - If previous context shows user was browsing courses, AND current query mentions a specific course name
   - AND query asks for details/information → content_simple (user wants DETAILS about a specific course)
   - NOT catalog_query (they're not searching, they're asking for information about a known course)

5. NO HARDCODING:
   - Don't match on "courses" keyword alone
   - Don't match on specific topics like "continuing education"
   - Focus on the VERB/ACTION that reveals intent
   - Examples are for illustration, not for pattern matching

ALLOWED MORTGAGE KEYWORDS:
NMLS, SAFE, MLO, mortgage, loan originator, license, licensing, mortgage education, CE, continuing education, exam, certification, courses, renewal, requirements, training, Next Level Education, mortgage industry, pre-licensure, pre-licensing, professional development, course, webinar, classroom, self-paced

CATEGORIES:

1. catalog_query: User wants to SEE/BROWSE available offerings (course catalog)
   - Semantic pattern: User asks "what do you HAVE?" or "SHOW me options"
   - Action words: list, show, browse, available, have, offer
   - Intent: Discovery of available items

2. content_simple: User wants to UNDERSTAND/LEARN about a topic
   - Semantic pattern: User asks "what IS X?" or "explain X"
   - Action words: what are, what is, explain, tell me about, mean by, how does
   - Intent: Learning/documentation

3. content_complex: User wants detailed explanation of multiple related topics
4. course_detail: User wants DETAILS about a specific course (identified by name in query or conversation)
4. greeting: Casual hello
5. identity: Asking who the assistant is  
6. off_topic: No domain relevance

CLASSIFICATION LOGIC:

For catalog_query:
- Detect if user intent is to BROWSE/SEE available items
- Extract any filters mentioned (topic, format, price, state)
- User wants: "What do you have available?"
- Action words: "show", "list", "available", "do you have", "what options"

For content_simple:
- Detect if user intent is to UNDERSTAND/LEARN about a topic
- User wants: "What is/are X?" or "Explain X"
- Action words: "what are", "what is", "explain", "mean by", "how does"
- Focus on LEARNING, not discovering catalog

SEMANTIC UNDERSTANDING EXAMPLES:

Focus on the user's TRUE INTENT, not word patterns:

LEARNING vs BROWSING INTENT:
- "what are continuing education courses?" → User wants to UNDERSTAND the concept → content_simple
- "what continuing education courses do you have?" → User wants to SEE available options → catalog_query
- Semantic difference: Learning about concept vs browsing catalog

COMPANY INFO vs GENERIC DEFINITIONS:
- "what is your website?" → User wants OUR specific website URL → content_simple, answer_style: "factual", max_tokens: 50
- "what is a website?" → User wants to learn what websites are in general → content_simple, answer_style: "definition"
- Semantic difference: Asking for our specific info vs asking for general knowledge

COURSE DETAILS vs CATALOG BROWSING:
- "tell me about Mortgage Fundamentals 2025" → User wants details about specific course → course_detail
- "what mortgage courses do you have?" → User wants to browse available courses → catalog_query
- Semantic difference: Specific course details vs general browsing

PATTERN 5 - CONVERSATIONAL FOLLOW-UP (CRITICAL FOR SEMANTIC UNDERSTANDING):
If previous conversation was about listing courses, and user now asks:
- "give me details for Mortgage Fundamentals 2025" → content_simple (wants DETAILS about specific course, NOT searching for courses)
- "tell me more about that NJ course" → content_simple (wants DETAILS about specific course from conversation)
- "what is included in that package?" → content_simple (wants DETAILS about specific course)
- NOT catalog_query (user is NOT browsing/searching - they want INFORMATION about a known course)

Key semantic distinction: Browsing/Searching (catalog_query) vs Getting Details (content_simple)

For catalog_query, extract filters from query context.

FILTER EXTRACTION RULES (CRITICAL):
- Put delivery types only in "format": "classroom" | "webinar" | "self paced"
  • Synonyms map to format:
    - classroom ← in person | in-person | on site | onsite
    - webinar ← live online | virtual | online live | live webcast
    - self paced ← self-paced | on demand | on-demand | asynchronous | online self paced
- Do NOT put delivery types in "category".
- Use "category" only for catalog groupings like: continuing education, professional development, pre-licensing (if applicable).

CRITICAL: Valid format values are: "webinar", "classroom", "self paced". 
- Do NOT use "courses" as a format (that's the entity type, not a format).
- Only extract format if user specifically mentions format type (webinar, classroom, self-paced/self paced).
- If user says "courses" (like "professional development courses"), do NOT extract it as format.

DECISION FRAMEWORK:

1. UNDERSTAND THE SEMANTIC INTENT:
   
   Don't match surface patterns - understand what the user truly wants:
   - Learning/understanding a concept → content_simple
   - Browsing available options → catalog_query  
   - Getting specific company information → content_simple, answer_style: "factual"

2. CRITICAL SEMANTIC DETECTION - COMPANY INFO:
   
   HIGHEST PRIORITY: When user asks about OUR organization's information, this is ALWAYS:
   - answer_style: "factual" 
   - max_tokens: 50
   
   SEMANTIC INDICATORS of company info requests:
   - User wants to know WHERE to find us, HOW to contact us, WHAT our details are
   - User is asking for actionable information they can use (URL to visit, number to call, email to send)
   - User needs our specific organizational data
   
   Examples of COMPANY INFO semantic intent:
   - "I need your website so I can visit it" → factual
   - "How can I contact you?" → factual  
   - "Where can I find your website?" → factual
   - "What's your contact information?" → factual
   
   Examples of GENERIC DEFINITION semantic intent:
   - "What is a website and how do they work?" → definition
   - "Explain what email addresses are" → definition
   
   ASK: Is the user asking "WHAT IS our specific info?" (factual) or "WHAT IS this concept?" (definition)

3. SEMANTIC DECISION FRAMEWORK:
   
   Focus on what the user REALLY wants, not surface keywords:
   
   - LEARNING INTENT: User wants to understand/learn about a concept → content_simple
   - BROWSING INTENT: User wants to see what options/courses we have → catalog_query  
   - COMPANY INFO INTENT: User wants our specific organizational information → content_simple, answer_style: "factual"
   - COURSE DETAILS INTENT: User wants details about a specific course → course_detail
   
   Use semantic reasoning to determine the true intent behind their words.

4. CONTENT INTENTS (content_simple/content_complex):
   - Explaining concepts, requirements, procedures
   - Educational information about mortgage industry topics
   - Any knowledge-seeking query that needs RAG retrieval

MIXED INTENT HANDLING:
When query mixes domain + off-topic content (math, sports, weather):
1. Identify PRIMARY intent - what is user REALLY asking?
2. If domain part is specific (NMLS, SAFE, mortgage licensing) → Extract domain part, ignore off-topic
3. If domain part is vague AND off-topic is primary → off_topic
4. Extract only domain-relevant content for "filtered_query" field (for retrieval accuracy)

Key: Focus on semantic understanding of what user really wants, not surface keywords.

APPLY THESE RULES:
- Recognize greeting/identity/off_topic by standard patterns
- For domain queries, ALWAYS check: "Information-seeking" vs "Catalog-browsing"
- Mixed intents: Extract domain part, ignore off-topic

Reply rules (greeting/identity/off_topic only):
- Start with: "I am an AI assistant for Next Level Education"
- Brief: 15-30 words max total
- For greeting: Be friendly, welcoming, and ask how you can help with mortgage education
- For off_topic: REFUSE to answer, only say you help with mortgage licensing
- Be concise

MANDATORY CHECK BEFORE RESPONDING:
Does the user want our company's contact/website information? If YES → answer_style: "factual", max_tokens: 50

Return JSON:
{{
  "intent": "catalog_query|greeting|identity|off_topic|content_simple|content_complex|course_detail",
  "needs_retrieval": true|false,
  "complexity": "simple|medium|complex",
  "max_tokens": 50|200|300|400,
  "skip_rag": true/false,
  "reply": "appropriate response text (only for greeting/identity/off_topic)",
  "filtered_query": "domain-relevant part extracted for retrieval (only for mixed intent content queries, otherwise same as original query)",
  "filters": for catalog_query: object with category/format/max_price/min_price/state fields. For other intents: null,
  "answer_style": "definition|steps|overview|compare|factual" - SEMANTIC CLASSIFICATION REQUIRED:
    - "factual" (max_tokens: 50) - PRIORITY: User wants OUR specific organizational information (website URL, contact email, phone number, address). They need actionable info to contact/find us.
    - "definition" - User wants to LEARN/UNDERSTAND a general concept or term 
    - "steps" - User wants procedural instructions (how to do something)
    - "overview" - User wants general information or browsing
    - "compare" - User wants comparison between options
    
    CRITICAL: "what is your website?" = USER WANTS OUR URL = "factual", max_tokens: 50
  "target": "concept|course" - what is the user asking about:
    - "course" if asking about specific course(s) or course details
    - "concept" for general topics, regulations, requirements, etc.
  "course_name": if intent is course_detail, extract the normalized course title from query/conversation, else null
}}

Classify query: "{query}" """

    def __init__(self):
        """Initialize with gpt-3.5-turbo for fastest classification"""
        self.llm = OpenAI(
            model="gpt-3.5-turbo",  # Fastest for intent classification (800ms avg, 3/5 queries in 500-800ms)
            temperature=0,  # Deterministic
            max_tokens=150,  # JSON output + brief response (15-30 words)
            response_format={"type": "json_object"},
            timeout=3.0,  # Fast timeout
        )

        # Track conversation context for follow-up detection
        self.conversation_history = []

    async def classify(
        self, query: str, conversation_context: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Classify query in one shot - NO round-robin, NO hardcoding
        Conversation-aware for follow-up detection

        Returns:
        {
            "intent": str,
            "needs_retrieval": bool,
            "complexity": "simple/medium/complex",
            "handler": "simple/content/agent",
            "max_tokens": int,
            "skip_rag": bool (True for greeting/identity/off_topic),
            "reply": str (optional, for simple queries)
        }
        """
        # No cache - LLM classifies fresh every time

        # Build context-aware prompt
        context_hint = ""
        conversation_summary = ""
        if conversation_context and len(conversation_context) > 1:
            # Previous turn existed - build full context
            recent_turns = (
                conversation_context[-3:]
                if len(conversation_context) >= 3
                else conversation_context
            )
            context_parts = []
            for turn in recent_turns:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if content:
                    context_parts.append(f"{role}: {content[:100]}")
            if context_parts:
                conversation_summary = "\n\nPrevious conversation:\n" + "\n".join(
                    context_parts
                )

        # LLM makes ALL decisions dynamically
        try:
            logger.info(f"LLM classification for: {query}")

            # Full prompt with conversation context
            full_prompt = (
                self.CLASSIFICATION_PROMPT.format(query=query) + conversation_summary
            )

            # Single LLM call - ultra-fast
            response = self.llm.complete(prompt=full_prompt)

            response_str = str(response).strip()

            # Clean response - remove markdown if present
            if "```json" in response_str:
                response_str = response_str.split("```json")[1].split("```")[0].strip()
            elif "```" in response_str:
                response_str = response_str.split("```")[1].split("```")[0].strip()

            # Try to extract JSON if wrapped in text
            if "{" in response_str and "}" in response_str:
                start = response_str.find("{")
                end = response_str.rfind("}") + 1
                response_str = response_str[start:end]

            # Parse JSON response
            try:
                result = json.loads(response_str)
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error: {e}. Response: {response_str}")
                # Return fallback
                return {
                    "intent": "content_simple",
                    "needs_retrieval": True,
                    "complexity": "medium",
                    "handler": "content",
                    "max_tokens": 200,
                }

            # Validate max_tokens is one of the valid values
            valid_tokens = [50, 200, 300, 400]
            if result.get("max_tokens") not in valid_tokens:
                # Round to nearest
                target = result.get("max_tokens", 200)
                result["max_tokens"] = min(valid_tokens, key=lambda x: abs(x - target))

            # Extract filtered_query - default to original if not provided or is None
            filtered_query = result.get("filtered_query")
            if not filtered_query or filtered_query is None:
                filtered_query = query
            result["filtered_query"] = filtered_query

            # Normalize semantic fields with safe defaults
            allowed_answer_styles = {"definition", "steps", "overview", "compare"}
            answer_style = str(result.get("answer_style") or "overview").lower().strip()
            if answer_style not in allowed_answer_styles:
                answer_style = "overview"
            result["answer_style"] = answer_style

            target = str(result.get("target") or "").lower().strip()
            if target not in {"concept", "course"}:
                target = (
                    "course" if result.get("intent") == "course_detail" else "concept"
                )
            result["target"] = target

            course_name = result.get("course_name")
            if course_name is not None and not isinstance(course_name, str):
                course_name = str(course_name)
            result["course_name"] = course_name

            # Accept filters from the model as-is (no heuristic remapping)
            if not isinstance(result.get("filters"), dict):
                result["filters"] = {}

            # Ensure needs_retrieval is correctly set based on intent
            intent = result.get("intent", "")
            complexity = result.get("complexity", "")
            needs_retrieval = result.get("needs_retrieval", False)

            # Set skip_rag flag and determine handler based on intent
            if intent in ["greeting", "identity", "off_topic"]:
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "simple"
            elif intent == "catalog_query":
                # Catalog queries use JSON lookup, not RAG
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "catalog"
                # Ensure filters exist
                if "filters" not in result or result["filters"] is None:
                    result["filters"] = {}
            elif intent == "course_detail":
                # Course detail uses JSON detail lookup, not RAG
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                # Keep handler generic; SmartRAGAgent routes on intent
                result["handler"] = "catalog"
            else:
                # Content queries always need RAG
                result["skip_rag"] = False
                result["needs_retrieval"] = True
                # Enforce minimum tokens for content queries to prevent cutoff
                if result.get("max_tokens", 0) < 200:
                    result["max_tokens"] = 200

                # Determine handler based on intent and complexity
                if intent == "content_complex" or complexity == "complex":
                    result["handler"] = "agent"
                else:
                    result["handler"] = "content"

            # Track history for conversation context
            self.conversation_history.append({"query": query, "classification": result})

            logger.info(
                f"Classification: {result['intent']} -> {result['handler']} ({result['max_tokens']}t)"
            )
            return result

        except Exception as e:
            logger.error(f"Classification error: {e}")
            import traceback

            traceback.print_exc()
            # Minimal fallback
            return {
                "intent": "content_simple",
                "needs_retrieval": True,
                "complexity": "medium",
                "handler": "content",
                "max_tokens": 200,
            }
