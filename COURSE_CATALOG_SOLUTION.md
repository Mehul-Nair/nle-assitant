# Problem Summary & Solution: Course Catalog Implementation

## 🔴 PROBLEM

### Current Issue

When users ask for course listings, the system returns generic blog content instead of actual structured course data.

**Example Failures:**

```
Query: "list courses for professional development"
Returns: Generic prose about professional development training
Expected: List of 3 actual courses (IDs: 4379, 2612, 2530)
```

**Query:** "can you list professional development courses?"
**Returns:**

```
Next Level Education offers a variety of professional development courses
tailored for mortgage professionals at all stages of their careers. Here's
what you can expect: Comprehensive Curriculum, Flexible Formats, NMLS
Approved... [generic marketing content]
```

**Expected:**

```
Professional Development Courses:

1. Emerging Trends In Mortgage Fraud - $59 - Webinar
2. Mortgage Fundamentals 2025 - $995 - Webinar
3. 90 Days to Impact! - $1,695 - Webinar
```

### Root Cause

1. **No Course Catalog Handler** - No dedicated system to query structured course data
2. **RAG Misrouting** - Course queries use semantic search on blog content instead of structured data
3. **Missing Course Filtering** - Can't filter by tags (Professional Development, Continuing Education), format (Webinar, Classroom), price, etc.
4. **No Intent for Course Queries** - Intent classifier doesn't distinguish between "list courses" vs "explain topic"

### Why This Happens

- Course data exists in `data/products/response.json` with rich metadata (tags, format, price)
- But system indexes blog posts and generic content into vector embeddings
- Semantic search returns "about professional development" content instead of actual course listings
- No connection between user's "list courses" query and the structured JSON course database

---

## ✅ SOLUTION

### Implementation Strategy: Option B - Structured Data Handler

Create a dedicated **CourseCatalogHandler** that queries the JSON database directly, bypassing RAG for course listing queries.

### Architecture

```
┌─────────────────────────────────────────────────┐
│  Enhanced IntentClassifier                    │
│  - Detects "course" keywords                    │
│  - Extracts filters from natural language       │
│  - Returns catalog_query intent                 │
└─────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────┐
│  SmartRAGAgent (Router)                        │
│  - Routes catalog_query → CourseCatalogHandler  │
│  - Routes content → RAG (existing)             │
└─────────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────────┐
│  CourseCatalogHandler (NEW)                    │
│  - Loads response.json once at startup          │
│  - Applies dynamic filters                     │
│  - Returns structured course list               │
└─────────────────────────────────────────────────┘
```

### Key Components

#### 1. Enhanced Intent Classifier

```python
# New detection logic
if "course" in query or "courses" in query:
    return {
        "intent": "catalog_query",
        "filters": extract_filters(query),  # {"category": "professional development"}
        "handler": "catalog"
    }
```

#### 2. CourseCatalogHandler (New)

```python
class CourseCatalogHandler:
    def query(self, filters: dict):
        """Filter courses by tags, format, price, state, etc."""

        # Load JSON once
        courses = self.courses

        # Apply dynamic filters
        for course in courses:
            if matches(course, filters):
                results.append(course)

        return format_response(results)
```

#### 3. Dynamic Filter Extraction

Use LLM to extract filters from natural language:

| User Query                         | Extracted Filters                                     |
| ---------------------------------- | ----------------------------------------------------- |
| "professional development courses" | `{"category": "professional development"}`            |
| "webinar courses under $100"       | `{"format": "webinar", "max_price": 100}`             |
| "NJ continuing education"          | `{"state": "NJ", "category": "continuing education"}` |

#### 4. Filterable Fields (from response.json)

**Tags** (Categories):

- `"Continuing Education"` (id: 11111)
- `"Professional Development"` (id: 2222)

**Format** (meta_data):

- `"Webinar"`
- `"Classroom"`
- `"Self Paced"`

**Price** (top-level):

- Numerical comparison (min/max)

**State** (from course name):

- "NJ", "PA", "FL"

**Duration** (meta_data):

- Filter by length

### Query Flow Examples

#### Example 1: "list professional development courses"

```
1. IntentClassifier: catalog_query, filter: "professional development"
2. CourseCatalogHandler: Query JSON by tag "Professional Development"
3. Returns: 3 courses (4379, 2612, 2530)
4. Format: Structured list with names, prices, formats
```

#### Example 2: "webinar courses under $100"

```
1. IntentClassifier: catalog_query, filters: {format: "webinar", max_price: 100}
2. CourseCatalogHandler: Filter by format AND price
3. Returns: All webinar courses priced ≤ $100
```

#### Example 3: "what is the NMLS exam?" (non-course query)

```
1. IntentClassifier: content_simple
2. SmartRAGAgent: Routes to existing RAG handler
3. Returns: Educational content from embeddings
```

---

## 🎯 BENEFITS

✅ **Precise Course Listings** - Returns actual courses, not blog posts  
✅ **Fast Performance** - Direct JSON lookup vs embedding search  
✅ **Flexible Filtering** - Support tags, format, price, state, duration  
✅ **Scalable Architecture** - Easy to add new filters  
✅ **Smart Routing** - Uses RAG for educational content, JSON for listings  
✅ **Mixed Intent Safe** - Filters out off-topic content

---

## 📋 IMPLEMENTATION TODO

- [ ] Enhance IntentClassifier to detect catalog_query intent
- [ ] Create CourseCatalogHandler to query response.json
- [ ] Add filter extraction logic (category, format, price, state)
- [ ] Implement dynamic filtering on JSON data
- [ ] Add formatting for course list responses
- [ ] Route catalog_query in SmartRAGAgent
- [ ] Test with various query patterns

---

## 📊 AFTER IMPLEMENTATION

**Query:** "list courses for professional development"  
**Returns:**

```
Professional Development Courses:

1. Emerging Trends In Mortgage Fraud
   Price: $59 | Format: Webinar
   Explore latest mortgage fraud trends...

2. Mortgage Fundamentals 2025
   Price: $995 | Format: Webinar
   Complete mortgage lifecycle course...

3. 90 Days to Impact!
   Price: $1,695 | Format: Webinar
   13-week coaching for MLOs...
```

✅ **SUCCESS** - Returns actual course data instead of generic content!
