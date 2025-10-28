"""
JSON data loader for Next Level Education content
"""

import json
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class JSONDataLoader:
    """Loads and processes JSON files from the data directory"""

    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir or settings.data_dir)
        self.loaded_data = {}

    def load_all_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """Load all JSON data from the data directory"""
        logger.info(f"Loading data from {self.data_dir}")

        # Load posts data
        posts_data = self._load_posts()
        if posts_data:
            self.loaded_data["posts"] = posts_data

        # Load products data
        products_data = self._load_products()
        if products_data:
            self.loaded_data["products"] = products_data

        # Load site pages data
        site_data = self._load_site_pages()
        if site_data:
            self.loaded_data["site"] = site_data

        logger.info(
            f"Loaded {sum(len(v) for v in self.loaded_data.values())} total documents"
        )
        return self.loaded_data

    def _load_posts(self) -> List[Dict[str, Any]]:
        """Load blog posts from posts directory"""
        posts_dir = self.data_dir / "posts"
        if not posts_dir.exists():
            logger.warning(f"Posts directory not found: {posts_dir}")
            return []

        posts = []

        # Load all_posts.json first
        all_posts_file = posts_dir / "all_posts.json"
        if all_posts_file.exists():
            try:
                with open(all_posts_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "posts" in data:
                        posts.extend(data["posts"])
                        logger.info(
                            f"Loaded {len(data['posts'])} posts from all_posts.json"
                        )
            except Exception as e:
                logger.error(f"Error loading all_posts.json: {e}")

        # Load individual post files
        for post_file in posts_dir.glob("post_*.json"):
            if post_file.name == "all_posts.json":
                continue

            try:
                with open(post_file, "r", encoding="utf-8") as f:
                    post_data = json.load(f)
                    posts.append(post_data)
            except Exception as e:
                logger.error(f"Error loading {post_file}: {e}")

        logger.info(f"Total posts loaded: {len(posts)}")
        return posts

    def _load_products(self) -> List[Dict[str, Any]]:
        """Load products/courses from products directory"""
        products_dir = self.data_dir / "products"
        if not products_dir.exists():
            logger.warning(f"Products directory not found: {products_dir}")
            return []

        products = []

        # Load main products file
        products_file = products_dir / "response.json"
        if products_file.exists():
            try:
                with open(products_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        products.extend(data)
                    else:
                        logger.warning("Products file format unexpected")
                logger.info(f"Loaded {len(products)} products")
            except Exception as e:
                logger.error(f"Error loading products: {e}")

        return products

    def _load_site_pages(self) -> List[Dict[str, Any]]:
        """Load site pages from site directory"""
        site_dir = self.data_dir / "site"
        if not site_dir.exists():
            logger.warning(f"Site directory not found: {site_dir}")
            return []

        site_pages = []

        # Load all JSON files in site directory
        for site_file in site_dir.glob("*.json"):
            try:
                with open(site_file, "r", encoding="utf-8") as f:
                    page_data = json.load(f)
                    site_pages.append(page_data)
            except Exception as e:
                logger.error(f"Error loading {site_file}: {e}")

        logger.info(f"Loaded {len(site_pages)} site pages")
        return site_pages

    def get_document_by_id(
        self, doc_id: str, doc_type: str
    ) -> Optional[Dict[str, Any]]:
        """Get a specific document by ID and type"""
        if doc_type not in self.loaded_data:
            return None

        for doc in self.loaded_data[doc_type]:
            if str(doc.get("id")) == str(doc_id):
                return doc
        return None

    def get_documents_by_type(self, doc_type: str) -> List[Dict[str, Any]]:
        """Get all documents of a specific type"""
        return self.loaded_data.get(doc_type, [])

    def search_documents(
        self, query: str, doc_type: str = None
    ) -> List[Dict[str, Any]]:
        """Simple text search across documents"""
        results = []
        search_types = [doc_type] if doc_type else self.loaded_data.keys()

        for dtype in search_types:
            for doc in self.loaded_data.get(dtype, []):
                # Search in title, content, and keywords
                searchable_text = " ".join(
                    [
                        doc.get("title", ""),
                        doc.get("content", ""),
                        " ".join(doc.get("keywords", [])),
                        " ".join(doc.get("topics", [])),
                    ]
                ).lower()

                if query.lower() in searchable_text:
                    results.append(doc)

        return results

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about loaded data"""
        stats = {
            "total_documents": sum(len(docs) for docs in self.loaded_data.values()),
            "by_type": {
                doc_type: len(docs) for doc_type, docs in self.loaded_data.items()
            },
            "data_dir": str(self.data_dir),
        }

        # Add content length statistics
        total_content_length = 0
        for docs in self.loaded_data.values():
            for doc in docs:
                total_content_length += doc.get("content_length", 0)
        stats["total_content_length"] = total_content_length

        return stats
