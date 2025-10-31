"""
Vector store and indexing system for Next Level Education RAG
"""

import os
from typing import List, Optional, Dict, Any
from pathlib import Path
import logging

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage

# VectorStore import removed - not needed for this implementation
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, NodeWithScore
from llama_index.core.postprocessor import SimilarityPostprocessor

# Try multiple import paths for BM25Retriever and QueryFusionRetriever
BM25Retriever = None
QueryFusionRetriever = None

try:
    from llama_index.retrievers.bm25 import BM25Retriever
except ImportError:
    try:
        from llama_index.core.retrievers import BM25Retriever
    except ImportError:
        BM25Retriever = None

try:
    from llama_index.core.retrievers import QueryFusionRetriever
except ImportError:
    try:
        from llama_index.retrievers import QueryFusionRetriever
    except ImportError:
        QueryFusionRetriever = None
import chromadb

from config.settings import settings
from src.data_processing.document_converter import DocumentConverter
from src.data_processing.json_loader import JSONDataLoader

logger = logging.getLogger(__name__)


class VectorIndexBuilder:
    """Builds and manages vector indices for Next Level Education content"""

    def __init__(self):
        # Configure SSL verification based on settings
        import ssl
        import os

        if not settings.verify_ssl:
            # Disable SSL verification globally
            os.environ["PYTHONHTTPSVERIFY"] = "0"
            ssl._create_default_https_context = ssl._create_unverified_context

        self.embed_model = OpenAIEmbedding(
            model=settings.openai_embedding_model, api_key=settings.openai_api_key
        )

        self.text_splitter = SentenceSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )

        self.vector_store = None
        self.index = None

    def build_index(
        self, force_rebuild: bool = False, fail_if_no_index: bool = False
    ) -> VectorStoreIndex:
        """Build or load the vector index"""
        indices_dir = Path(settings.indices_dir)
        indices_dir.mkdir(exist_ok=True)

        # Check if we should use existing index
        if not force_rebuild and self._index_exists():
            logger.info("Loading existing index...")
            try:
                return self._load_existing_index()
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}")
                if fail_if_no_index:
                    raise Exception(
                        f"Cannot load existing index and fail_if_no_index=True: {e}"
                    )
                logger.info("Falling back to building new index...")

        if fail_if_no_index:
            raise Exception(
                "No existing index found and fail_if_no_index=True. Please run 'python build_indices.py' first."
            )

        logger.info("Building new index...")
        return self._build_new_index()

    def _index_exists(self) -> bool:
        """Check if index already exists in chroma_persist_dir"""
        persist_dir = Path(settings.chroma_persist_dir)
        # Check for the actual files that exist in your persist directory
        return (persist_dir / "index_store.json").exists() and (
            persist_dir / "docstore.json"
        ).exists()

    def _load_existing_index(self) -> VectorStoreIndex:
        """Load existing index from storage"""
        try:
            logger.info(f"Attempting to load index from: {settings.chroma_persist_dir}")

            # Recreate ChromaDB connection for loading
            chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

            # Try to get existing collection, fallback to creating new one
            try:
                chroma_collection = chroma_client.get_collection("nextleveled_docs")
                logger.info(
                    f"Found existing collection 'nextleveled_docs' with {chroma_collection.count()} items"
                )
            except Exception as e:
                logger.warning(
                    f"Could not get existing collection: {e}. Creating new one."
                )
                chroma_collection = chroma_client.create_collection("nextleveled_docs")

            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # Create storage context with both file storage AND vector store
            storage_context = StorageContext.from_defaults(
                persist_dir=settings.chroma_persist_dir, vector_store=vector_store
            )
            logger.info(f"Storage context created with ChromaDB, loading index...")

            self.index = load_index_from_storage(
                storage_context=storage_context, embed_model=self.embed_model
            )
            logger.info("Successfully loaded existing index")

            return self.index

        except Exception as e:
            logger.error(f"Error loading existing index: {e}")
            import traceback

            logger.error(traceback.format_exc())
            logger.info("Falling back to building new index...")
            return self._build_new_index()

    def _build_new_index(self) -> VectorStoreIndex:
        """Build a new index from documents"""
        try:
            # Load and convert documents
            json_loader = JSONDataLoader()
            json_loader.load_all_data()

            converter = DocumentConverter(json_loader)
            documents = converter.convert_all_to_documents()

            # Filter by domain
            documents = converter.filter_documents_by_domain(documents)

            logger.info(f"Building index with {len(documents)} documents")

            # Setup ChromaDB with persistent client
            chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
            chroma_collection = chroma_client.get_or_create_collection(
                "nextleveled_docs"
            )
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # Create storage context
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            # Build index
            self.index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=self.embed_model,
                transformations=[self.text_splitter],
            )

            # Persist index to same directory as ChromaDB for consistency
            self.index.storage_context.persist(persist_dir=settings.chroma_persist_dir)

            logger.info(
                f"Successfully built and persisted index to {settings.chroma_persist_dir}"
            )
            return self.index

        except Exception as e:
            logger.error(f"Error building index: {e}")
            raise

    def get_query_engine(
        self, similarity_top_k: int = None, fail_if_no_index: bool = True
    ) -> Any:
        """Get a query engine from the index"""
        if not self.index:
            self.index = self.build_index(fail_if_no_index=fail_if_no_index)

        return self.index.as_query_engine(
            similarity_top_k=similarity_top_k or settings.similarity_top_k
        )

    def get_chat_engine(
        self, similarity_top_k: int = None, fail_if_no_index: bool = True
    ) -> Any:
        """Get a chat engine from the index"""
        if not self.index:
            self.index = self.build_index(fail_if_no_index=fail_if_no_index)

        return self.index.as_chat_engine(
            similarity_top_k=similarity_top_k or settings.similarity_top_k
        )

    def get_retriever(
        self, similarity_top_k: int = None, fail_if_no_index: bool = True
    ) -> Any:
        """Get a retriever from the index"""
        if not self.index:
            self.index = self.build_index(fail_if_no_index=fail_if_no_index)

        return self.index.as_retriever(
            similarity_top_k=similarity_top_k or settings.similarity_top_k
        )

    def get_hybrid_retriever(self, fail_if_no_index: bool = True) -> Any:
        """Build a LlamaIndex-native hybrid retriever with BM25 + Vector fused via RRF and multi-query.

        Returns a retriever compatible with RetrieverQueryEngine (supports .retrieve()).
        """
        if not self.index:
            self.index = self.build_index(fail_if_no_index=fail_if_no_index)

        # Check if required components are available
        if BM25Retriever is None or QueryFusionRetriever is None:
            logger.warning(
                "BM25Retriever or QueryFusionRetriever not available. Falling back to vector-only retriever."
            )
            return self.get_retriever(fail_if_no_index=fail_if_no_index)

        # Prepare BM25 over raw documents
        try:
            # Recreate documents for BM25 from the data loader/converter to avoid relying on index internals
            json_loader = JSONDataLoader()
            json_loader.load_all_data()
            converter = DocumentConverter(json_loader)
            documents = converter.convert_all_to_documents()
            documents = converter.filter_documents_by_domain(documents)
        except Exception as e:
            logger.error(f"Failed to prepare documents for BM25 retriever: {e}")
            raise

        # Try different approaches to create BM25 retriever
        try:
            # Method 1: Try from_documents if available (new package API)
            if hasattr(BM25Retriever, "from_documents"):
                bm25 = BM25Retriever.from_documents(
                    documents, similarity_top_k=settings.bm25_top_k
                )
            elif hasattr(BM25Retriever, "from_defaults"):
                # Method 2: Try from_defaults (alternative API)
                bm25 = BM25Retriever.from_defaults(
                    docstore=self.index.docstore, similarity_top_k=settings.bm25_top_k
                )
            else:
                # Method 3: Try alternative initialization with nodes
                # Get all nodes from the index
                all_nodes = list(self.index.docstore.docs.values())
                if not all_nodes:
                    raise ValueError("No nodes found in docstore")

                # Create BM25 retriever with nodes
                bm25 = BM25Retriever(
                    nodes=all_nodes, similarity_top_k=settings.bm25_top_k
                )
        except Exception as bm25_error:
            logger.error(f"Failed to create BM25Retriever: {bm25_error}")
            logger.info("Falling back to vector-only retrieval")
            return self.get_retriever(fail_if_no_index=fail_if_no_index)
        vec_ret = self.index.as_retriever(similarity_top_k=settings.vector_top_k)

        fusion = QueryFusionRetriever(
            retrievers=[bm25, vec_ret],
            num_queries=settings.fusion_num_queries,
            mode="reciprocal_rerank",
            use_async=True,
        )

        # Wrap with a similarity cutoff to stabilize low-signal outputs
        self._similarity_filter = SimilarityPostprocessor(
            similarity_cutoff=settings.similarity_cutoff
        )

        class _HybridRetriever:
            def __init__(self, fusion_ret, sim_filter, docstore, promote_parent: bool):
                self._fusion = fusion_ret
                self._sim_filter = sim_filter
                self._docstore = docstore
                self._promote = promote_parent

            def retrieve(self, query: str):
                nodes = self._fusion.retrieve(query)
                nodes = self._sim_filter.postprocess_nodes(nodes)
                if not self._promote:
                    return nodes
                # Promote to parent documents (coarse): map chunk -> source Document
                promoted = []
                seen = set()
                for n in nodes:
                    try:
                        ref_id = getattr(n.node, "ref_doc_id", None) or getattr(
                            n.node, "doc_id", None
                        )
                        if not ref_id or ref_id in seen:
                            continue
                        parent_doc = self._docstore.get_document(ref_id)
                        if parent_doc:
                            promoted.append(
                                NodeWithScore(node=parent_doc, score=n.score)
                            )
                            seen.add(ref_id)
                    except Exception:
                        # Fallback: keep child node if promotion fails
                        promoted.append(n)
                return promoted or nodes

        return _HybridRetriever(
            fusion,
            self._similarity_filter,
            self.index.docstore,
            settings.use_parent_promotion,
        )

    def search_documents(
        self, query: str, similarity_top_k: int = None
    ) -> List[NodeWithScore]:
        """Search for relevant documents"""
        retriever = self.get_retriever(similarity_top_k)
        return retriever.retrieve(query)

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the index"""
        if not self.index:
            return {"error": "No index loaded"}

        try:
            # Get basic stats
            stats = {
                "index_type": "VectorStoreIndex",
                "embedding_model": settings.openai_embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "similarity_top_k": settings.similarity_top_k,
            }

            # Try to get document count
            try:
                retriever = self.get_retriever(
                    similarity_top_k=100
                )  # Reduced from 1000
                # This is a rough estimate - get many results to count
                results = retriever.retrieve("mortgage")
                stats["estimated_document_count"] = len(
                    set(node.node_id for node in results)
                )
            except:
                stats["estimated_document_count"] = "unknown"

            return stats

        except Exception as e:
            return {"error": f"Error getting stats: {e}"}

    def rebuild_index(self) -> VectorStoreIndex:
        """Force rebuild the index"""
        logger.info("Force rebuilding index...")

        # Clear existing data
        try:
            chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
            chroma_client.delete_collection("nextleveled_docs")
        except:
            pass

        # Remove existing index files
        indices_dir = Path(settings.indices_dir)
        if indices_dir.exists():
            import shutil

            shutil.rmtree(indices_dir)

        return self.build_index(force_rebuild=True)


class DomainValidator:
    """Validates that content is from the allowed domain"""

    @staticmethod
    def validate_document(doc: Document) -> bool:
        """Validate that a document is from the allowed domain"""
        source = doc.metadata.get("source", "")
        return source == settings.allowed_domain

    @staticmethod
    def validate_nodes(nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Filter nodes to only include those from allowed domain"""
        valid_nodes = []
        for node in nodes:
            if DomainValidator.validate_document(node.node):
                valid_nodes.append(node)
            else:
                logger.warning(
                    f"Filtered out node from {node.node.metadata.get('source', 'unknown')}"
                )

        return valid_nodes

    @staticmethod
    def validate_query_results(results: List[NodeWithScore]) -> List[NodeWithScore]:
        """Validate query results and filter by domain"""
        return DomainValidator.validate_nodes(results)
