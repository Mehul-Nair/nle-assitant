"""
Course Catalog Handler
Queries structured course data from response.json based on filters
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class CourseCatalogHandler:
    """Handler for querying and filtering course catalog from JSON"""

    def __init__(self, json_path: str = "data/products/response.json"):
        """Initialize with course data path"""
        self.json_path = Path(json_path)
        self.courses = []
        # Tags to ignore when building category suggestions or summaries
        # Keyed by lowercased tag names/slugs for O(1) lookup
        self.neglect_tags: Dict[str, bool] = {
            "hidden from course catalog": True,
            "hidden-from-course-catalog": True,
            "contact us for enrollment": True,
            "contact-us-for-enrollment": True,
        }
        self._load_courses()

    def _load_courses(self):
        """Load courses from JSON file"""
        try:
            if not self.json_path.exists():
                logger.error(f"Course catalog not found: {self.json_path}")
                return

            with open(self.json_path, "r", encoding="utf-8") as f:
                self.courses = json.load(f)
                logger.info(f"[OK] Loaded {len(self.courses)} courses from catalog")
        except Exception as e:
            logger.error(f"[ERROR] Failed to load course catalog: {e}")
            self.courses = []

    def get_available_categories(self) -> List[str]:
        """Return a sorted list of available course categories based on tags."""
        categories: set[str] = set()
        for course in self.courses:
            for tag in course.get("tags", []):
                name = (tag.get("name") or "").strip()
                slug = (tag.get("slug") or "").strip()
                name_l = name.lower()
                slug_l = slug.lower()
                if not name:
                    continue
                # Skip neglected tags
                if name_l in self.neglect_tags or slug_l in self.neglect_tags:
                    continue
                categories.add(name)
        return sorted(categories)

    def get_course_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Return best matching course by name (case-insensitive exact or contains)"""
        if not name:
            return None
        name_lower = name.lower().strip()
        if not name_lower:
            return None

        # Try exact (case-insensitive)
        for course in self.courses:
            if course.get("name", "").lower() == name_lower:
                return course

        # Try contains
        candidates = [
            c for c in self.courses if name_lower in c.get("name", "").lower()
        ]
        if candidates:
            # Prefer shortest name that contains query (likely more exact)
            return sorted(candidates, key=lambda c: len(c.get("name", "")))[0]

        return None

    def search_courses_by_name(self, name: str) -> List[Dict[str, Any]]:
        """Return list of likely matches by substring search"""
        if not name:
            return []
        name_lower = name.lower().strip()
        if not name_lower:
            return []

        matches = [c for c in self.courses if name_lower in c.get("name", "").lower()]
        return matches

    def query(self, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Filter courses based on provided criteria

        Args:
            filters: Dict with possible keys:
                - category: str (e.g., "professional development", "continuing education")
                - format: str (e.g., "webinar", "classroom", "self paced")
                - max_price: int (maximum price)
                - min_price: int (minimum price)
                - state: str (e.g., "NJ", "PA", "FL")
                - duration_min: int (minimum duration in minutes)
                - duration_max: int (maximum duration in minutes)

        Returns:
            List of matching course dictionaries
        """
        if not filters:
            return self.courses

        matching = []
        for course in self.courses:
            if self._matches_filters(course, filters):
                matching.append(course)

        logger.info(f"Found {len(matching)} matching courses")
        return matching

    def _matches_filters(self, course: Dict, filters: Dict) -> bool:
        """Check if a course matches all provided filters"""

        # Filter by category/tags
        if filters.get("category"):
            category = filters["category"].lower()
            if not self._has_category(course, category):
                return False

        # Filter by format
        if filters.get("format"):
            format_val = filters["format"].lower()
            # Ignore "courses" as it's not a valid format (webinar, classroom, self paced are valid)
            if format_val in ["courses", "course"]:
                # Don't filter by format
                pass
            else:
                course_format = self._get_format(course).lower()
                if course_format != format_val and format_val not in course_format:
                    return False

        # Filter by price range
        if filters.get("max_price"):
            try:
                course_price = float(course.get("price", "0"))
                if course_price > filters["max_price"]:
                    return False
            except ValueError:
                pass

        if filters.get("min_price"):
            try:
                course_price = float(course.get("price", "0"))
                if course_price < filters["min_price"]:
                    return False
            except ValueError:
                pass

        # Filter by state
        if filters.get("state"):
            if not self._has_state(course, filters["state"]):
                return False

        # Filter by duration
        if filters.get("duration_min"):
            duration_sec = self._get_duration_seconds(course)
            if duration_sec and duration_sec < (filters["duration_min"] * 60):
                return False

        if filters.get("duration_max"):
            duration_sec = self._get_duration_seconds(course)
            if duration_sec and duration_sec > (filters["duration_max"] * 60):
                return False

        return True

    def _has_category(self, course: Dict, category: str) -> bool:
        """Check if course has the specified category in tags"""
        category_lower = category.lower()

        for tag in course.get("tags", []):
            tag_name = tag.get("name", "").lower()
            tag_slug = tag.get("slug", "").lower()

            if category_lower in tag_name or category_lower in tag_slug:
                return True

        return False

    def _get_format(self, course: Dict) -> str:
        """Extract format from meta_data"""
        for meta in course.get("meta_data", []):
            if meta.get("key") == "format":
                return meta.get("value", "")
        return ""

    def _has_state(self, course: Dict, state: str) -> bool:
        """Check if course name or description contains state abbreviation"""
        state = state.upper()
        course_name = course.get("name", "").upper()
        description = course.get("short_description", "").upper()

        # Check for state in name or description
        if state in course_name or state in description:
            return True

        # Also check in tags
        for tag in course.get("tags", []):
            if state in tag.get("name", "").upper():
                return True

        return False

    def _get_duration_seconds(self, course: Dict) -> Optional[int]:
        """Extract duration in seconds from meta_data"""
        for meta in course.get("meta_data", []):
            if meta.get("key") == "duration":
                try:
                    return int(meta.get("value", "0"))
                except ValueError:
                    return None
        return None

    def format_course_details(self, course: Dict) -> str:
        """
        Format detailed information about a single course

        Args:
            course: Course dictionary

        Returns:
            Detailed formatted string with full course information
        """
        lines = []

        # Course name
        name = course.get("name", "Unnamed Course")
        lines.append(f"📚 **{name}**\n")

        # Price
        price = course.get("price", "N/A")
        lines.append(f"💵 **Price:** ${price}\n")

        # Format
        format_val = self._get_format(course)
        if format_val:
            lines.append(f"📋 **Format:** {format_val}\n")

        # Duration
        duration_sec = self._get_duration_seconds(course)
        if duration_sec:
            hours = duration_sec // 3600
            minutes = (duration_sec % 3600) // 60
            if hours > 0:
                lines.append(
                    f"⏱️ **Duration:** {hours} hour{'s' if hours > 1 else ''}"
                    + (f" {minutes} minutes" if minutes > 0 else "")
                    + "\n"
                )
            elif minutes > 0:
                lines.append(f"⏱️ **Duration:** {minutes} minutes\n")

        # Tags/Categories
        tags = course.get("tags", [])
        if tags:
            tag_names = [
                tag.get("name")
                for tag in tags
                if tag.get("name") != "Hidden from Course Catalog"
            ]
            if tag_names:
                lines.append(f"🏷️ **Category:** {', '.join(tag_names)}\n")

        # Description (clean HTML)
        import re

        description = course.get("description", "") or course.get(
            "short_description", ""
        )
        if description:
            # Clean HTML
            description = re.sub("<[^<]+?>", "", description)
            # Remove excessive whitespace
            description = " ".join(description.split())
            lines.append(f"\n📝 **Description:**\n{description}\n")

        # NMLS IDs if present
        nmls_ids = re.findall(r"NMLS ID:\s*(\d+)", description)
        if nmls_ids:
            lines.append(f"\n🆔 **NMLS ID(s):** {', '.join(set(nmls_ids))}\n")

        # Permalink
        permalink = course.get("permalink", "")
        if permalink:
            lines.append(f"\n🔗 **Course Link:** {permalink}")

        return "\n".join(lines)

    def format_course_list(
        self, courses: List[Dict], format_style: str = "list"
    ) -> str:
        """
        Format courses as a response string

        Args:
            courses: List of course dictionaries
            format_style: "list" for structured list, "detailed" for prose

        Returns:
            Formatted string with course information
        """
        if not courses:
            categories = self.get_available_categories()
            if categories:
                lines = [
                    "I couldn't find any courses matching your criteria.",
                    "Here are available course categories:",
                ]
                for name in categories[:12]:
                    lines.append(f"- {name}")
                if len(categories) > 12:
                    lines.append("- ...")
                return "\n".join(lines)
            return "I couldn't find any courses matching your criteria. Please try different filters or ask about available courses."

        if format_style == "list":
            return self._format_as_list(courses)
        else:
            return self._format_as_detailed(courses)

    def format_catalog_starter(
        self, courses: List[Dict], filters: Dict[str, Any]
    ) -> str:
        """Return a minimal, non-redundant starter text for catalog queries.

        The frontend will render rich course cards; this text should avoid repeating
        course details and only provide a concise summary plus suggested next actions.
        """
        total = len(courses)
        if total == 0:
            return (
                "I couldn't find any courses matching your criteria. "
                "Try adjusting filters like category, format (self paced, webinar, classroom), state, or price."
            )

        # Build a short hint based on filters present
        hints: list[str] = []
        cat = (filters.get("category") or "").strip()
        fmt = (filters.get("format") or "").strip()
        st = (filters.get("state") or "").strip()
        if cat:
            hints.append(cat)
        if fmt:
            hints.append(fmt)
        if st:
            hints.append(st)

        scope = (" ".join(hints)).strip()
        scope_text = f" for {scope}" if scope else ""

        # Starter text avoids listing names/descriptions
        return (
            f"I found {total} course{'s' if total != 1 else ''}{scope_text}. "
            "You can refine by format, state, duration, or price, or ask for details on a specific course."
        )

    def build_course_cards(self, courses: List[Dict]) -> List[Dict[str, Any]]:
        """Build a list of card objects suitable for frontend rendering.

        Each card includes: name, price, format, description (short), permalink, tags
        """
        cards: List[Dict[str, Any]] = []
        import re

        for course in courses:
            name = course.get("name", "Unnamed Course")
            price = course.get("price", "N/A")
            fmt = self._get_format(course)
            desc = course.get("short_description", "") or course.get("description", "")
            desc = re.sub("<[^<]+?>", "", desc)
            if len(desc) > 220:
                desc = desc[:220] + "..."
            link = course.get("permalink", "")
            tags = [t.get("name") for t in course.get("tags", []) if t.get("name")]
            # Prefer primary image src, fallback to thumbnail if present
            image = None
            images = course.get("images", []) or []
            if images:
                first = images[0] or {}
                image = first.get("src") or first.get("thumbnail") or None
            cards.append(
                {
                    "name": name,
                    "price": price,
                    "format": fmt,
                    "description": desc,
                    "permalink": link,
                    "tags": tags,
                    "image": image,
                }
            )
        return cards

    def _format_as_list(self, courses: List[Dict]) -> str:
        """Format courses as a structured list"""
        lines = ["Here are the courses:"]

        for i, course in enumerate(courses, 1):
            name = course.get("name", "Unnamed Course")
            price = course.get("price", "N/A")
            format_val = self._get_format(course)
            description = course.get("short_description", "")

            # Clean HTML tags from description
            import re

            description = re.sub("<[^<]+?>", "", description)

            # Bullet style, compact
            summary_parts = [name]
            if price:
                summary_parts.append(f"${price}")
            if format_val:
                summary_parts.append(format_val)

            lines.append("- " + " • ".join(summary_parts))

            if description:
                # Limit description length
                desc = (
                    description[:150] + "..." if len(description) > 150 else description
                )
                lines.append(f"  {desc}")

        return "\n".join(lines)

    def _format_as_detailed(self, courses: List[Dict]) -> str:
        """Format courses as detailed prose"""
        if len(courses) == 1:
            course = courses[0]
            name = course.get("name", "Unnamed Course")
            price = course.get("price", "N/A")
            format_val = self._get_format(course)
            description = course.get("short_description", "")

            import re

            description = re.sub("<[^<]+?>", "", description)

            response = f"Yes! I found the course:\n\n{name}\nPrice: ${price}"
            if format_val:
                response += f" | Format: {format_val}"
            if description:
                response += f"\n\n{description}"

            return response
        else:
            # Start with summary
            lines = [f"Yes! I found {len(courses)} courses:"]

            for i, course in enumerate(courses, 1):
                name = course.get("name", "Unnamed Course")
                price = course.get("price", "N/A")

                lines.append(f"\n{i}. {name} (${price})")

            lines.append("\nWould you like more details about any specific course?")
            return "\n".join(lines)
