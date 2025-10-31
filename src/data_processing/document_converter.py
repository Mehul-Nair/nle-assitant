"""
Document converter for transforming JSON data to LlamaIndex Documents
"""

from typing import List, Dict, Any, Optional
from llama_index.core import Document
from llama_index.core.schema import NodeWithScore
import logging

from config.settings import CONTENT_TYPE_MAPPINGS, DOCUMENT_TYPE_PRIORITIES
from src.data_processing.json_loader import JSONDataLoader

logger = logging.getLogger(__name__)


class DocumentConverter:
    """Converts JSON data to LlamaIndex Document objects"""

    def __init__(self, json_loader: JSONDataLoader):
        self.json_loader = json_loader

    def convert_all_to_documents(self) -> List[Document]:
        """Convert all loaded JSON data to LlamaIndex Documents"""
        documents = []

        # Convert posts
        posts = self.json_loader.get_documents_by_type("posts")
        documents.extend(self._convert_posts_to_documents(posts))

        # Convert products
        products = self.json_loader.get_documents_by_type("products")
        documents.extend(self._convert_products_to_documents(products))

        # Convert site pages
        site_pages = self.json_loader.get_documents_by_type("site")
        documents.extend(self._convert_site_pages_to_documents(site_pages))

        logger.info(f"Converted {len(documents)} documents")
        return documents

    def _convert_posts_to_documents(
        self, posts: List[Dict[str, Any]]
    ) -> List[Document]:
        """Convert blog posts to Documents"""
        documents = []

        for post in posts:
            try:
                # Extract main content
                content = post.get("content", "")
                title = post.get("title", "")

                # Create document text
                doc_text = f"Title: {title}\n\n{content}"

                # Extract metadata
                metadata = self._extract_post_metadata(post)

                # Create Document
                doc = Document(
                    text=doc_text,
                    metadata=metadata,
                    id_=f"post_{post.get('id', 'unknown')}",
                )

                documents.append(doc)

            except Exception as e:
                logger.error(f"Error converting post {post.get('id', 'unknown')}: {e}")

        logger.info(f"Converted {len(documents)} blog posts")
        return documents

    def _convert_products_to_documents(
        self, products: List[Dict[str, Any]]
    ) -> List[Document]:
        """Convert products/courses to Documents"""
        documents = []

        for product in products:
            try:
                # Extract content from description and overview
                description = product.get("description", "")
                short_description = product.get("short_description", "")
                name = product.get("name", "")

                # Get overview from meta_data
                overview = ""
                nmls_id = ""
                duration = ""
                format_type = ""

                for meta in product.get("meta_data", []):
                    if meta.get("key") == "overview":
                        overview = meta.get("value", "")
                    elif meta.get("key") == "nmls_id":
                        nmls_id = meta.get("value", "")
                    elif meta.get("key") == "duration":
                        duration = meta.get("value", "")
                    elif meta.get("key") == "format":
                        format_type = meta.get("value", "")

                # Create document text with better formatting for courses
                doc_text = f"Course Name: {name}\n"

                # Add price information
                price = product.get("price", "0")
                if price and price != "0":
                    doc_text += f"Price: ${price}\n"
                else:
                    doc_text += "Price: Free\n"

                # Add format and duration
                if format_type:
                    doc_text += f"Format: {format_type}\n"
                if duration:
                    duration_minutes = (
                        int(duration) // 60 if duration.isdigit() else duration
                    )
                    doc_text += f"Duration: {duration_minutes} minutes\n"

                # Add NMLS ID
                if nmls_id:
                    doc_text += f"NMLS Course ID: {nmls_id}\n"

                # Add descriptions
                if short_description:
                    doc_text += f"\nDescription: {short_description}\n"
                if description:
                    doc_text += f"\nFull Description: {description}\n"
                if overview:
                    doc_text += f"\nCourse Overview: {overview}\n"

                # Add URL
                url = product.get("permalink", "")
                if url:
                    doc_text += f"\nCourse URL: {url}\n"

                # Extract metadata
                metadata = self._extract_product_metadata(
                    product, nmls_id, duration, format_type
                )

                # Create Document
                doc = Document(
                    text=doc_text,
                    metadata=metadata,
                    id_=f"product_{product.get('id', 'unknown')}",
                )

                documents.append(doc)

            except Exception as e:
                logger.error(
                    f"Error converting product {product.get('id', 'unknown')}: {e}"
                )

        logger.info(f"Converted {len(documents)} products/courses")
        return documents

    def _convert_site_pages_to_documents(
        self, site_pages: List[Dict[str, Any]]
    ) -> List[Document]:
        """Convert site pages to Documents with semantic enhancement

        Adds a semantic topic, top-level headings, a compact paragraph summary,
        and extracts key phrases (e.g., core values) into text and metadata.
        """
        documents = []

        for page in site_pages:
            try:
                # Extract content
                content = page.get("content", "")
                title = page.get("title", "")
                page_name = page.get("page_name", "")
                headings = page.get("headings", [])
                paragraphs = page.get("paragraphs", [])

                # Build semantic prefix using page_name and headings for better retrieval
                # Convert page_name from snake_case to Title Case for readability
                semantic_topic = page_name.replace("_", " ").title()

                # Add key headings to semantic context
                key_headings = [
                    h.get("text", "") for h in headings if h.get("level", 0) <= 2
                ]
                if key_headings:
                    heading_context = " | ".join(key_headings[:3])
                else:
                    heading_context = ""

                # Build compact paragraph summary (first 1-2 non-empty paragraphs, trimmed)
                summary_lines: list[str] = []
                for p in paragraphs:
                    text = (p or "").strip()
                    if not text:
                        continue
                    if len(text) > 300:
                        text = text[:300].rstrip() + "..."
                    summary_lines.append(text)
                    if len(summary_lines) >= 2:
                        break
                summary_text = " ".join(summary_lines) if summary_lines else ""

                # Extract key phrases (e.g., core values lines like "Customer First – ...")
                key_phrases: list[str] = []
                for p in paragraphs:
                    t = (p or "").strip()
                    if not t:
                        continue
                    if " – " in t or " - " in t or ": " in t:
                        label = None
                        for sep in [" – ", " - ", ": "]:
                            if sep in t:
                                label = t.split(sep, 1)[0].strip()
                                break
                        if label and 2 <= len(label) <= 80:
                            key_phrases.append(label)
                # De-dup and cap
                seen_labels = set()
                dedup_phrases = []
                for kp in key_phrases:
                    low = kp.lower()
                    if low not in seen_labels:
                        seen_labels.add(low)
                        dedup_phrases.append(kp)
                key_phrases = dedup_phrases[:10]

                # Compose semantic prefix
                prefix_parts: list[str] = [f"Topic: {semantic_topic}"]
                if heading_context:
                    prefix_parts.append(f"Key Sections: {heading_context}")
                if summary_text:
                    prefix_parts.append(f"Summary: {summary_text}")
                if key_phrases:
                    prefix_parts.append(f"Key Phrases: {', '.join(key_phrases)}")
                semantic_prefix = "\n".join(prefix_parts) + "\n\n"

                # Helper: segment content into heading-level sections using heading marker positions
                def segment_content_by_headings(
                    full_text: str, heading_list: List[Dict[str, Any]]
                ) -> List[Dict[str, Any]]:
                    sections: List[Dict[str, Any]] = []
                    if not full_text or not heading_list:
                        return sections
                    # Find indices of each heading text within content
                    indices = []
                    for h in heading_list:
                        h_text = (h.get("text") or "").strip()
                        if not h_text:
                            continue
                        idx = full_text.find(h_text)
                        if idx != -1:
                            indices.append((idx, h))
                    if not indices:
                        return sections
                    indices.sort(key=lambda x: x[0])
                    for i, (start_idx, h) in enumerate(indices):
                        end_idx = (
                            indices[i + 1][0]
                            if i + 1 < len(indices)
                            else len(full_text)
                        )
                        sec_text = full_text[start_idx:end_idx].strip()
                        if sec_text:
                            sections.append({"heading": h, "text": sec_text})
                    return sections

                # Build section documents (heading-level parents)
                sections = segment_content_by_headings(content, headings)

                if sections:
                    for si, sec in enumerate(sections):
                        h = sec.get("heading", {})
                        h_text = h.get("text", "")
                        h_level = h.get("level", 0)
                        heading_path = h_text

                        # Section semantic prefix
                        sec_prefix_parts: list[str] = [f"Topic: {semantic_topic}"]
                        if heading_context:
                            sec_prefix_parts.append(f"Key Sections: {heading_context}")
                        if summary_text:
                            sec_prefix_parts.append(f"Summary: {summary_text}")
                        if key_phrases:
                            sec_prefix_parts.append(
                                f"Key Phrases: {', '.join(key_phrases)}"
                            )
                        sec_prefix = "\n".join(sec_prefix_parts) + "\n\n"

                        # Section document text includes its heading and sliced content
                        sec_text = f"{sec_prefix}Page: {title}\nHeading: {h_text}\n\n{sec.get('text','')}"

                        sec_meta = self._extract_site_page_metadata(page)
                        sec_meta["semantic_topic"] = semantic_topic.lower()
                        if key_phrases:
                            sec_meta["keywords_enriched"] = ", ".join(key_phrases)
                        sec_meta["heading_path"] = heading_path
                        sec_meta["heading_level"] = h_level
                        sec_meta["parent_id"] = f"site_{page_name}::sec::{si}"

                        doc = Document(
                            text=sec_text,
                            metadata=sec_meta,
                            id_=f"site_{page_name}::sec::{si}",
                        )
                        documents.append(doc)
                else:
                    # Fallback: single page document if we cannot section
                    doc_text = f"{semantic_prefix}Page: {title}\n\n{content}"
                    metadata = self._extract_site_page_metadata(page)
                    metadata["semantic_topic"] = semantic_topic.lower()
                    if key_phrases:
                        metadata["keywords_enriched"] = ", ".join(key_phrases)
                    doc = Document(
                        text=doc_text, metadata=metadata, id_=f"site_{page_name}"
                    )
                    documents.append(doc)

            except Exception as e:
                logger.error(
                    f"Error converting site page {page.get('page_name', 'unknown')}: {e}"
                )

        logger.info(f"Converted {len(documents)} site pages")
        return documents

    def _extract_post_metadata(self, post: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from blog post"""
        return {
            "document_type": "blog_post",
            "content_type": post.get("content_type", "educational_tips"),
            "source": post.get("source", "nextleveled.com"),
            "url": post.get("link", ""),
            "title": post.get("title", ""),
            "date": post.get("date", ""),
            "author_id": post.get("author_id", ""),
            "keywords": ", ".join(post.get("keywords", [])),
            "topics": ", ".join(post.get("topics", [])),
            "content_length": post.get("content_length", 0),
            "slug": post.get("slug", ""),
            "priority": DOCUMENT_TYPE_PRIORITIES.get("blog_post", 3),
        }

    def _extract_product_metadata(
        self,
        product: Dict[str, Any],
        nmls_id: str = "",
        duration: str = "",
        format_type: str = "",
    ) -> Dict[str, Any]:
        """Extract metadata from product/course"""
        return {
            "document_type": "course",
            "content_type": "course",
            "source": "nextleveled.com",
            "url": product.get("permalink", ""),
            "title": product.get("name", ""),
            "price": product.get("price", ""),
            "sku": product.get("sku", ""),
            "nmls_id": nmls_id,
            "duration": duration,
            "format": format_type,
            "status": product.get("status", ""),
            "priority": DOCUMENT_TYPE_PRIORITIES.get("course", 2),
        }

    def _extract_site_page_metadata(self, page: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from site page"""
        return {
            "document_type": "site_page",
            "content_type": "company_info",
            "source": page.get("source", "nextleveled.com"),
            "url": page.get("url", ""),
            "title": page.get("title", ""),
            "page_name": page.get("page_name", ""),
            "content_length": page.get("content_length", 0),
            "keywords": ", ".join(page.get("keywords", [])),
            "topics": ", ".join(page.get("topics", [])),
            "priority": DOCUMENT_TYPE_PRIORITIES.get("site_page", 3),
        }

    def filter_documents_by_domain(self, documents: List[Document]) -> List[Document]:
        """Filter documents to ensure only nextleveled.com content"""
        from config.settings import settings

        filtered_docs = []
        for doc in documents:
            if doc.metadata.get("source") == settings.allowed_domain:
                filtered_docs.append(doc)
            else:
                logger.warning(
                    f"Filtered out document from {doc.metadata.get('source', 'unknown')}"
                )

        logger.info(
            f"Filtered to {len(filtered_docs)} documents from {settings.allowed_domain}"
        )
        return filtered_docs

    def get_documents_by_type(self, doc_type: str) -> List[Document]:
        """Get documents filtered by type"""
        all_docs = self.convert_all_to_documents()
        return [
            doc for doc in all_docs if doc.metadata.get("document_type") == doc_type
        ]

    def get_documents_by_content_type(self, content_type: str) -> List[Document]:
        """Get documents filtered by content type"""
        all_docs = self.convert_all_to_documents()
        return [
            doc for doc in all_docs if doc.metadata.get("content_type") == content_type
        ]
