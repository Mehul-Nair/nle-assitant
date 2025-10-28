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
        """Convert site pages to Documents"""
        documents = []

        for page in site_pages:
            try:
                # Extract content
                content = page.get("content", "")
                title = page.get("title", "")
                page_name = page.get("page_name", "")

                # Create document text
                doc_text = f"Page: {title}\n\n{content}"

                # Extract metadata
                metadata = self._extract_site_page_metadata(page)

                # Create Document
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
