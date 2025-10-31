"""
Ultra-Fast Intent Classifier using gpt-5-nano
Single-shot classification with structured output - NO round-robin
"""

from typing import Dict, Any, Optional, List
from llama_index.llms.openai import OpenAI
import json
import logging
import os
from config.settings import settings
from config.prompts import SEMANTIC_ROUTER_PROMPT

logger = logging.getLogger(__name__)


class IntentClassifier:
    """Ultra-fast intent classification - single LLM call, no round-robin, no hardcoding"""

    # Optimized prompt for speed and quality (semantic, not pattern-based)
    CLASSIFICATION_PROMPT = """You are an intent classifier. Understand the USER'S GOAL, not words.

Think about WHAT the user is trying to accomplish:

DOMAIN SCOPE (very important):
- This assistant only covers: mortgage industry, licensing, SAFE Act, NMLS, Next Level Education company info, and our courses.
- If the query is math/general knowledge/programming/other unrelated topics, classify as off_topic with a brief reply and set skip_rag=true.

DEFINITION/EXPLANATION (content_simple + definition):
- User goal: Understand the GENERAL MEANING or NATURE of an abstract concept, term, role, status, or category
- Semantic nature: Asking "what is X?" where X is a CONCEPT/CATEGORY/STATUS, and the answer describes the concept itself
- Key distinction: The question targets understanding a TYPE/CATEGORY in general, not checking if a specific instance has it
- Decision test: Would the answer be the same regardless of which specific instance you're looking at? If yes → definition
- Answer describes: What the concept MEANS, not what a specific entity DOES, HAS, or IS
- Examples of definition queries: "what is an NMLS approved provider?" (understanding what the status means), "what is continuing education?" (understanding the concept)

COMPANY INFO (content_simple + specific_info):
- User goal: Learn facts, attributes, services, statuses, or information about a SPECIFIC ENTITY (Next Level Education company)
- Semantic nature: Asking about a PARTICULAR ORGANIZATION's characteristics, offerings, facts, attributes, or STATUSES
- Key distinction: The question targets learning about a specific company/organization, not understanding a general concept
- Decision test: Is the user asking "does [specific company] have X?" or "is [specific company] X?" → specific_info
- Critical distinction: Questions checking if a SPECIFIC COMPANY has a status/attribute are specific_info, not definition
  * "is Next Level Education NMLS approved?" → specific_info (checking if company has status)
  * "does NLE have NMLS approval?" → specific_info (checking company's status)
  * NOT "what is an NMLS approved provider?" → that's definition (understanding what the status means)
- Distinction from definition: Questions about a COMPANY's services/status/info ask about the ENTITY's attributes, not the meaning of the concept/status itself
- This is DOMAIN knowledge that requires RAG retrieval
- Use answer_style: specific_info
- For company info queries, rephrase filtered_query to explicitly mention "Next Level Education" to improve retrieval accuracy

IDENTITY (identity intent - AI assistant only):
- Questions about the AI assistant/chatbot itself, NOT about the company
- Semantic cue: Is the user asking about the nature of this conversational agent?
- If asking about company people/info, classify as content_simple + specific_info instead

PROCEDURAL (content_simple + steps):
- Questions requiring sequential instructions or how-to guidance

UNDERSTAND THE SEMANTIC DIFFERENCE:

CRITICAL DECISION BOUNDARY for course-related queries:

metadata_info (content_simple + metadata_info):
- User asks about: TAXONOMY, STRUCTURE, CLASSIFICATION SYSTEM
- Question can be answered WITHOUT querying actual course inventory
- Answer is CATALOG-INVARIANT (doesn't change when courses are added/removed)
- Semantic cues: "what categories exist?", "what types of offerings?", "how are courses organized?", "what classifications do you use?"
- The answer describes the SYSTEM OF ORGANIZATION, not specific items
- Examples:
  * "what kind of courses does next level education provide?" → metadata_info (asking about the classification/types)
  * "what course categories exist?" → metadata_info
  * "do you offer pre-licensing, continuing education, and professional development?" → metadata_info (asking about whether these categories exist)
  * "what types of course formats do you support?" → metadata_info (asking about format taxonomy)
  * "what's the difference between pre-licensing and continuing education?" → metadata_info (asking about category definitions)

catalog_query:
- User asks about: ACTUAL COURSES, AVAILABILITY, SPECIFIC INSTANCES
- Question REQUIRES querying actual course inventory/database
- Answer depends on CURRENT CATALOG STATE (changes when courses are added/removed)
- Semantic cues: "what courses do you have?", "show me courses for...", "list available courses", "do you have courses in Texas?"
- The answer lists or filters ACTUAL COURSE ITEMS
- Examples:
  * "what courses do you offer?" → catalog_query (implicit request to browse/see courses)
  * "show me CE courses for California" → catalog_query
  * "do you have live pre-licensing classes next month?" → catalog_query
  * "list exam prep courses" → catalog_query

DECISION PROCESS:
1. Can this question be answered the same way if the catalog was empty? → metadata_info
2. Does this question require listing/browsing actual course items? → catalog_query
3. Is the user asking about the STRUCTURE/TAXONOMY or about SPECIFIC INSTANCES?

Key insight: "what kind of courses" asks about the CLASSIFICATION SYSTEM (metadata_info), while "what courses" asks about INSTANCES (catalog_query).

Greeting/identity/off_topic should include a brief reply.

FILTER EXTRACTION (for catalog_query only):
- Extract filters semantically, not by pattern matching.
- Allowed canonical filters:
  - category: one of ["continuing education", "pre-licensing", "professional development"]
  - format: one of ["self paced", "webinar", "classroom"]
  - price: use keys min_price and/or max_price (integers, USD)
  - state: two-letter US state code (e.g., NJ, PA, FL)
  - duration: use keys duration_min and/or duration_max (in minutes)
- Map synonyms to canonical values:
  - category synonyms:
    - "ce", "continuing ed", "continuing-education" → "continuing education"
    - "prelicense", "pre licensing", "prelicensing", "ple" → "pre-licensing"
    - "pro dev", "pd", "professional dev" → "professional development"
  - format synonyms:
    - "on-demand", "on demand", "asynchronous", "at your own pace", "recorded" → "self paced"
    - "live online", "zoom", "virtual live", "web cast", "webcast" → "webinar"
    - "in person", "in-person", "on site", "onsite", "class" → "classroom"
- If a filter is implied by the user's wording, extract it. If ambiguous, leave it empty.
 - Numeric extraction examples:
   - "under $200", "below 150", "<= 99" → max_price
   - "$100-$300", "between 60 and 90 minutes" → min/max range
   - "2 hours", "under 2 hours", "90 min", "1.5h" → duration in minutes
   - "in NJ", "for Florida", "Pennsylvania" → normalize to two-letter code

Return strict JSON only (intent MUST be one of: content_simple, content_complex, catalog_query, course_detail, greeting, identity, off_topic). Do NOT generate any natural-language reply here; the agent will handle messaging.

Additionally return a calibrated confidence score in [0,1]:
- 0.9–1.0: clear, unambiguous, in-domain, intent obvious, filters clear
- 0.7–0.89: in-domain but some ambiguity or overlapping intents
- 0.55–0.69: in-domain but unclear, likely needs follow-up clarification
- <0.55: low confidence; prefer general_qa fallback

For filtered_query field:
- Definition questions: Keep the ORIGINAL query exactly as-is (e.g., "what is nmls license" stays "what is nmls license")
- Company info questions: Rephrase to focus on company-specific information (e.g., "what is your phone number" becomes "Next Level Education contact phone number")
- All other queries: Keep original query unchanged

{{
  "intent": "content_simple|catalog_query|course_detail|greeting|identity|off_topic",
  "needs_retrieval": true,
  "complexity": "simple|medium|complex",
  "max_tokens": 200,
  "skip_rag": false,
  "filtered_query": "<ACTUAL_QUERY_OR_REPHRASED_VERSION>",
  "filters": {{
    "category": null,
    "format": null,
    "min_price": null,
    "max_price": null,
    "state": null,
    "duration_min": null,
    "duration_max": null
  }},
  "answer_style": "definition|steps|overview|compare|specific_info|metadata_info",
  "target": "concept|course",
  "course_name": null,
  "confidence": 0.0
}}

Classify query: "{query}"""

    def __init__(self):
        """Initialize with gpt-3.5-turbo for better semantic understanding"""
        self.llm = OpenAI(
            model="gpt-3.5-turbo",
            temperature=(
                settings.router_temperature
                if getattr(settings, "semantic_router_enabled", False)
                else 0
            ),
            max_tokens=200,
            response_format={"type": "json_object"},
            timeout=5.0,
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

            # Choose semantic router prompt if enabled
            if getattr(settings, "semantic_router_enabled", False):
                # Avoid Python .format() on a prompt that contains literal JSON braces
                # Only substitute the two placeholders we expect.
                full_prompt = SEMANTIC_ROUTER_PROMPT.replace("{query}", query).replace(
                    "{conversation_summary}", conversation_summary or ""
                )
            else:
                full_prompt = (
                    self.CLASSIFICATION_PROMPT.format(query=query)
                    + conversation_summary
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
                # Log and return minimal fallback, but include context in logs
                fallback_result = {
                    "intent": "content_simple",
                    "needs_retrieval": True,
                    "complexity": "medium",
                    "handler": "content",
                    "max_tokens": 200,
                    "filtered_query": query,
                    "filters": {},
                    "answer_style": "overview",
                    "target": "concept",
                    "course_name": None,
                }
                try:
                    logger.info(
                        "Intent JSON (fallback after decode error): %s",
                        json.dumps(fallback_result, ensure_ascii=False),
                    )
                except Exception:
                    logger.info("Intent JSON (fallback repr): %r", fallback_result)
                return fallback_result

            # Validate max_tokens is one of the valid values
            valid_tokens = [50, 200, 300, 400]
            if result.get("max_tokens") not in valid_tokens:
                # Round to nearest
                target = result.get("max_tokens", 200)
                result["max_tokens"] = min(valid_tokens, key=lambda x: abs(x - target))

            # Extract filtered_query - default to original if not provided or is invalid
            filtered_query = result.get("filtered_query")

            # Check for invalid filtered_query values (instruction text, placeholders, etc.)
            invalid_patterns = [
                "Keep the ORIGINAL query as-is",
                "<ACTUAL_QUERY_OR_REPHRASED_VERSION>",
                "ACTUAL_QUERY_OR_REPHRASED_VERSION",
                "Only modify for company info queries",
            ]

            # Use original query if filtered_query is None, empty, or contains invalid patterns
            if (
                not filtered_query
                or filtered_query is None
                or any(pattern in filtered_query for pattern in invalid_patterns)
                or len(filtered_query.strip()) == 0
            ):
                filtered_query = query

            result["filtered_query"] = filtered_query

            # Normalize semantic fields with safe defaults
            allowed_answer_styles = {
                "definition",
                "steps",
                "overview",
                "compare",
                "specific_info",
                "metadata_info",
            }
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

            # Normalize and enrich filters semantically (synonym mapping + fallback to query)
            def _normalize_filters(
                raw_filters: Any, source_query: str, intent: str = ""
            ) -> Dict[str, Any]:
                filters: Dict[str, Any] = {}
                if isinstance(raw_filters, dict):
                    # copy primitive values only
                    for k, v in raw_filters.items():
                        key_l = str(k).strip().lower()
                        if isinstance(v, str) and v.strip():
                            filters[key_l] = v.strip().lower()
                        elif isinstance(v, (int, float)):
                            filters[key_l] = v

                q = (source_query or "").lower()

                # Canonical sets
                category_canon = {
                    "continuing education": [
                        "continuing education",
                        "continuing ed",
                        "ce",
                        "cont ed",
                        "continuing-education",
                    ],
                    "pre-licensing": [
                        "pre-licensing",
                        "pre licensing",
                        "prelicensing",
                        "prelicense",
                        "ple",
                    ],
                    "professional development": [
                        "professional development",
                        "professional dev",
                        "pro dev",
                        "pd",
                    ],
                }

                format_canon = {
                    "self paced": [
                        "self paced",
                        "self-paced",
                        "on-demand",
                        "on demand",
                        "asynchronous",
                        "recorded",
                        "at your own pace",
                    ],
                    "webinar": [
                        "webinar",
                        "live online",
                        "zoom",
                        "virtual live",
                        "web cast",
                        "webcast",
                    ],
                    "classroom": [
                        "classroom",
                        "in person",
                        "in-person",
                        "on site",
                        "onsite",
                        "class",
                        "in class",
                    ],
                }

                def map_to_canonical(
                    value: str, mapping: Dict[str, List[str]]
                ) -> Optional[str]:
                    val = value.strip().lower()
                    # direct hit
                    for canon, syns in mapping.items():
                        if val == canon or val in syns:
                            return canon
                    # substring inference
                    for canon, syns in mapping.items():
                        if any(s in val for s in syns) or canon in val:
                            return canon
                    return None

                def infer_from_text(
                    text: str, mapping: Dict[str, List[str]]
                ) -> Optional[str]:
                    t = text.lower()
                    for canon, syns in mapping.items():
                        if canon in t:
                            return canon
                        for s in syns:
                            if s in t:
                                return canon
                    return None

                # Normalize existing entries
                category_val = filters.get("category") or filters.get("course_type")
                format_val = filters.get("format") or filters.get("format_type")

                if category_val:
                    mapped = map_to_canonical(category_val, category_canon)
                    if mapped:
                        filters["category"] = mapped
                # Only infer category/format for catalog queries, not definition/general_qa queries
                # (This prevents "NMLS license" from extracting "continuing education" category)
                elif intent in {"catalog_query", "course_catalog"}:
                    inferred = infer_from_text(q, category_canon)
                    if inferred:
                        filters["category"] = inferred

                if format_val:
                    mapped = map_to_canonical(format_val, format_canon)
                    if mapped:
                        filters["format"] = mapped
                elif intent in {"catalog_query", "course_catalog"}:
                    inferred = infer_from_text(q, format_canon)
                    if inferred:
                        filters["format"] = inferred

                # -------- Numeric & state extraction --------
                import re

                def extract_prices(text: str) -> Dict[str, int]:
                    d: Dict[str, int] = {}
                    # ranges like $100-$300 or 100 to 300
                    m = re.search(
                        r"\$?\s*(\d{1,6})\s*(?:-|to|–|—)\s*\$?\s*(\d{1,6})", text
                    )
                    if m:
                        lo = int(m.group(1))
                        hi = int(m.group(2))
                        d["min_price"], d["max_price"] = min(lo, hi), max(lo, hi)
                        return d
                    m = re.search(
                        r"(?:under|below|<=|less than)\s*\$?\s*(\d{1,6})", text
                    )
                    if m:
                        d["max_price"] = int(m.group(1))
                        return d
                    m = re.search(
                        r"(?:over|above|>=|more than)\s*\$?\s*(\d{1,6})", text
                    )
                    if m:
                        d["min_price"] = int(m.group(1))
                        return d
                    m = re.search(r"\$\s*(\d{1,6})", text)
                    if m:
                        d["max_price"] = int(m.group(1))
                    return d

                def to_minutes(num: float, unit: str) -> int:
                    unit = unit.lower()
                    if unit.startswith("h"):
                        return int(round(num * 60))
                    return int(round(num))

                def extract_duration(text: str) -> Dict[str, int]:
                    d: Dict[str, int] = {}
                    m = re.search(
                        r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)\s*(?:-|to|–|—)\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)",
                        text,
                    )
                    if m:
                        n1 = float(m.group(1))
                        u1 = m.group(2)
                        n2 = float(m.group(3))
                        u2 = m.group(4)
                        d["duration_min"] = min(to_minutes(n1, u1), to_minutes(n2, u2))
                        d["duration_max"] = max(to_minutes(n1, u1), to_minutes(n2, u2))
                        return d
                    m = re.search(
                        r"(?:under|below|<=|less than)\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)",
                        text,
                    )
                    if m:
                        d["duration_max"] = to_minutes(float(m.group(1)), m.group(2))
                        return d
                    m = re.search(
                        r"(?:over|above|>=|more than)\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)",
                        text,
                    )
                    if m:
                        d["duration_min"] = to_minutes(float(m.group(1)), m.group(2))
                        return d
                    m = re.search(
                        r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)",
                        text,
                    )
                    if m:
                        d["duration_max"] = to_minutes(float(m.group(1)), m.group(2))
                        return d
                    return d

                state_map = {
                    "alabama": "AL",
                    "alaska": "AK",
                    "arizona": "AZ",
                    "arkansas": "AR",
                    "california": "CA",
                    "colorado": "CO",
                    "connecticut": "CT",
                    "delaware": "DE",
                    "florida": "FL",
                    "georgia": "GA",
                    "hawaii": "HI",
                    "idaho": "ID",
                    "illinois": "IL",
                    "indiana": "IN",
                    "iowa": "IA",
                    "kansas": "KS",
                    "kentucky": "KY",
                    "louisiana": "LA",
                    "maine": "ME",
                    "maryland": "MD",
                    "massachusetts": "MA",
                    "michigan": "MI",
                    "minnesota": "MN",
                    "mississippi": "MS",
                    "missouri": "MO",
                    "montana": "MT",
                    "nebraska": "NE",
                    "nevada": "NV",
                    "new hampshire": "NH",
                    "new jersey": "NJ",
                    "new mexico": "NM",
                    "new york": "NY",
                    "north carolina": "NC",
                    "north dakota": "ND",
                    "ohio": "OH",
                    "oklahoma": "OK",
                    "oregon": "OR",
                    "pennsylvania": "PA",
                    "rhode island": "RI",
                    "south carolina": "SC",
                    "south dakota": "SD",
                    "tennessee": "TN",
                    "texas": "TX",
                    "utah": "UT",
                    "vermont": "VT",
                    "virginia": "VA",
                    "washington": "WA",
                    "west virginia": "WV",
                    "wisconsin": "WI",
                    "wyoming": "WY",
                }

                # Parse values from query
                price_q = extract_prices(q)
                duration_q = extract_duration(q)
                state_val = None
                # Two-letter state
                m_state = re.search(r"\b([a-z]{2})\b", q)
                if m_state and m_state.group(1).upper() in state_map.values():
                    state_val = m_state.group(1).upper()
                if not state_val:
                    for name, abbr in state_map.items():
                        if name in q:
                            state_val = abbr
                            break

                # Merge with any numeric values provided by the model
                if isinstance(raw_filters, dict):
                    for key in [
                        "min_price",
                        "max_price",
                        "duration_min",
                        "duration_max",
                        "state",
                    ]:
                        if raw_filters.get(key) is not None:
                            filters[key] = raw_filters.get(key)

                # Build normalized dict
                normalized: Dict[str, Any] = {}
                if filters.get("category") in category_canon.keys():
                    normalized["category"] = filters["category"]
                if filters.get("format") in format_canon.keys():
                    normalized["format"] = filters["format"]
                # State
                state_norm = filters.get("state")
                if isinstance(state_norm, str):
                    s_u = state_norm.upper()
                    if s_u in state_map.values():
                        normalized["state"] = s_u
                    else:
                        s_lower = state_norm.lower()
                        if s_lower in state_map:
                            normalized["state"] = state_map[s_lower]
                elif state_val:
                    normalized["state"] = state_val
                # Prices
                min_price = (
                    filters.get("min_price")
                    if isinstance(filters.get("min_price"), (int, float))
                    else price_q.get("min_price")
                )
                max_price = (
                    filters.get("max_price")
                    if isinstance(filters.get("max_price"), (int, float))
                    else price_q.get("max_price")
                )
                if isinstance(min_price, (int, float)):
                    normalized["min_price"] = int(min_price)
                if isinstance(max_price, (int, float)):
                    normalized["max_price"] = int(max_price)
                # Durations (minutes)
                dmin = (
                    filters.get("duration_min")
                    if isinstance(filters.get("duration_min"), (int, float))
                    else duration_q.get("duration_min")
                )
                dmax = (
                    filters.get("duration_max")
                    if isinstance(filters.get("duration_max"), (int, float))
                    else duration_q.get("duration_max")
                )
                if isinstance(dmin, (int, float)):
                    normalized["duration_min"] = int(dmin)
                if isinstance(dmax, (int, float)):
                    normalized["duration_max"] = int(dmax)

                return {k: v for k, v in normalized.items() if v is not None}

            # Merge router-proposed filters and top-level filters, then normalize
            router_filters = {}
            try:
                router_filters = (result.get("retrieval") or {}).get("filters") or {}
            except Exception:
                router_filters = {}
            merged_filters = {}
            if isinstance(router_filters, dict):
                merged_filters.update(router_filters)
            if isinstance(result.get("filters"), dict):
                merged_filters.update(result.get("filters") or {})
            result["filters"] = _normalize_filters(
                merged_filters, query, result.get("intent", "")
            )

            # Parse model-provided confidence (0..1), clamp and default to 0.5 if missing
            llm_conf = result.get("confidence")
            try:
                llm_conf = float(llm_conf)
            except Exception:
                llm_conf = 0.5
            llm_conf = max(0.0, min(1.0, llm_conf))
            result["confidence"] = llm_conf

            # Build a lightweight retrieval plan hint
            retrieval_filters: Dict[str, Any] = {}
            if result.get("answer_style") in {"specific_info"}:
                retrieval_filters["source"] = ["site"]

            # Get router-provided source filters if available
            router_retrieval = result.get("retrieval") or {}
            router_source = (router_retrieval.get("filters") or {}).get("source")
            if router_source and isinstance(router_source, list):
                retrieval_filters["source"] = router_source

            result["retrieval"] = {
                "query": result.get("filtered_query") or query,
                "filters": retrieval_filters,
            }

            # Ensure needs_retrieval is correctly set based on intent
            intent = result.get("intent", "")
            complexity = result.get("complexity", "")
            needs_retrieval = result.get("needs_retrieval", False)

            # Normalize non-standard intent labels from LLM
            intent_lower = intent.lower().replace(" ", "_")
            if "company_info" in intent_lower or "specific_info" in intent_lower:
                result["intent"] = "content_simple"
                if result.get("answer_style") != "specific_info":
                    result["answer_style"] = "specific_info"
                intent = "content_simple"

            # Set skip_rag flag and determine handler based on intent
            if intent in [
                "greeting",
                "identity",
                "off_topic",
                "chit_chat",
                "handoff",
                "unknown",
                "out_of_domain",
            ]:
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "simple"
            elif intent in ["catalog_query", "course_catalog"]:
                # Catalog queries use JSON lookup, not RAG
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "catalog"
                # Ensure filters exist
                if "filters" not in result or result["filters"] is None:
                    result["filters"] = {}
            elif intent in ["course_detail"]:
                # Course detail uses JSON detail lookup, not RAG
                result["intent"] = "course_detail"
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "catalog"
            elif result.get("answer_style") == "metadata_info":
                # Metadata questions use structured data, not RAG
                result["skip_rag"] = True
                result["needs_retrieval"] = False
                result["handler"] = "content"  # Will be routed to metadata_info handler
                result["intent"] = "content_simple"  # Ensure intent is set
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

            # Ensure retrieval filters.source is always set when needs_retrieval is True
            if result.get("needs_retrieval", False):
                # Ensure retrieval structure exists
                if "retrieval" not in result:
                    result["retrieval"] = {}
                if "filters" not in result["retrieval"]:
                    result["retrieval"]["filters"] = {}

                retrieval_filters = result["retrieval"]["filters"]
                source_list = retrieval_filters.get("source")

                # Check if source is missing or empty
                if (
                    not source_list
                    or not isinstance(source_list, list)
                    or len(source_list) == 0
                ):
                    # Set default sources based on intent
                    if intent in ["site_content", "content_simple"]:
                        retrieval_filters["source"] = ["site"]
                    elif intent == "blog":
                        retrieval_filters["source"] = ["blog"]
                    elif intent == "general_qa":
                        retrieval_filters["source"] = ["site", "blog"]
                    else:
                        # Default fallback: search all sources
                        retrieval_filters["source"] = ["site", "blog"]

            # Track history for conversation context
            self.conversation_history.append({"query": query, "classification": result})

            logger.info(
                f"Classification: {result['intent']} -> {result['handler']} ({result['max_tokens']}t) | answer_style: {result.get('answer_style', 'NOT PROVIDED')}"
            )

            # Always emit debug-level JSON for deep inspection
            try:
                logger.debug("Intent JSON: %s", json.dumps(result, ensure_ascii=False))
            except Exception:
                # Fallback if serialization fails for any reason
                logger.debug("Intent JSON (repr): %r", result)

            # Opt-in info-level JSON (set INTENT_LOG_JSON=1 to see this in normal logs)
            if os.getenv("INTENT_LOG_JSON", "0") == "1":
                try:
                    logger.info(
                        "Intent JSON: %s", json.dumps(result, ensure_ascii=False)
                    )
                except Exception:
                    logger.info("Intent JSON (repr): %r", result)

            # Debug: log full result if answer_style is missing
            if (
                not result.get("answer_style")
                or result.get("answer_style") == "overview"
            ):
                logger.warning(f"⚠️ answer_style not detected! Full result: {result}")

            return result

        except Exception as e:
            logger.error(f"Classification error: {e}")
            import traceback

            traceback.print_exc()
            # Minimal fallback, but log it for visibility
            fallback_result = {
                "intent": "content_simple",
                "needs_retrieval": True,
                "complexity": "medium",
                "handler": "content",
                "max_tokens": 200,
                "filtered_query": query,
                "filters": {},
                "answer_style": "overview",
                "target": "concept",
                "course_name": None,
            }
            try:
                logger.info(
                    "Intent JSON (fallback after exception): %s",
                    json.dumps(fallback_result, ensure_ascii=False),
                )
            except Exception:
                logger.info("Intent JSON (fallback repr): %r", fallback_result)
            return fallback_result
