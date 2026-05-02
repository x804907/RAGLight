from __future__ import annotations
import logging
import uuid
from typing import List, Dict, Optional, Any
from typing_extensions import override

from langchain_core.documents import Document

from ..document_processing.document_processor import DocumentProcessor
from .vector_store import VectorStore
from ..embeddings.embeddings_model import EmbeddingsModel


class QdrantVS(VectorStore):
    """
    Concrete implementation for Qdrant using the qdrant-client library.

    Supports local (on-disk) and remote (HTTP) modes.
    Supports search_type: "semantic" (default), "bm25", "hybrid".
    """

    def __init__(
        self,
        collection_name: str,
        embeddings_model: EmbeddingsModel,
        persist_directory: str = None,
        custom_processors: Optional[Dict[str, DocumentProcessor]] = None,
        host: str = None,
        port: int = 6333,
        search_type: str = "semantic",
        alpha: float = 0.5,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError:
            raise ImportError(
                "qdrant-client is required to use QdrantVS. "
                "Install it with: pip install raglight[qdrant]"
            )

        super().__init__(
            persist_directory, embeddings_model, custom_processors, search_type, alpha
        )

        self.collection_name = collection_name
        self._classes_collection_name = f"{collection_name}_classes"

        if host:
            self.client = QdrantClient(host=host, port=port)
        elif persist_directory:
            self.client = QdrantClient(path=persist_directory)
        else:
            raise ValueError(
                "Invalid configuration: provide host OR persist_directory."
            )

        sample = embeddings_model.embed_query("probe")
        self._vector_size = len(sample)

        self._ensure_collection(self.collection_name)
        self._ensure_collection(self._classes_collection_name)

        bm25_path = self._bm25_path()
        if bm25_path and bm25_path.exists():
            self._bm25.load(bm25_path)
        elif search_type in ("bm25", "hybrid"):
            self._rebuild_bm25_from_qdrant()

    def _rebuild_bm25_from_qdrant(self) -> None:
        try:
            records, _ = self.client.scroll(
                collection_name=self.collection_name, limit=10_000, with_payload=True
            )
            texts = [
                r.payload.get("page_content", "")
                for r in records
                if r.payload and r.payload.get("page_content")
            ]
            if texts:
                self._bm25.add_documents(texts)
        except Exception as e:
            logging.warning(f"Could not rebuild BM25 from Qdrant: {e}")

    def _ensure_collection(self, name: str) -> None:
        from qdrant_client.models import Distance, VectorParams

        existing = [c.name for c in self.client.get_collections().collections]
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self._vector_size, distance=Distance.COSINE
                ),
            )

    def _add_to_collection(
        self, collection_name: str, documents: List[Document]
    ) -> List[str]:
        """
        Add documents to a Qdrant collection.
        
        Returns:
            List of document IDs that were added.
        """
        from qdrant_client.models import PointStruct

        ids = [str(uuid.uuid4()) for _ in documents]
        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings_model.embed_documents(texts)
        
        points = [
            PointStruct(
                id=doc_id,
                vector=vector,
                payload={
                    "page_content": text,
                    **(doc.metadata if isinstance(doc.metadata, dict) else {}),
                },
            )
            for doc_id, text, vector, doc in zip(ids, texts, vectors, documents)
        ]
        self.client.upsert(collection_name=collection_name, points=points)
        return ids

    def _get_documents_by_source(self, collection_name: str, source: str) -> List[Document]:
        """Get all documents from a collection where metadata.source == source."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        try:
            filter_condition = Filter(
                must=[
                    FieldCondition(key="source", match=MatchValue(value=source))
                ]
            )
            
            records, _ = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=filter_condition,
                limit=10_000,
                with_payload=True,
                with_vectors=False,
            )
            
            documents = []
            for record in records:
                payload = record.payload or {}
                page_content = payload.pop("page_content", "")
                documents.append(Document(page_content=page_content, metadata=payload))
            
            return documents
        except Exception as e:
            logging.warning(f"⚠️ Failed to get documents for source {source}: {e}")
            return []

    def _delete_by_source(self, collection_name: str, source: str) -> int:
        """Delete all documents from a collection where metadata.source == source."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        try:
            filter_condition = Filter(
                must=[
                    FieldCondition(key="source", match=MatchValue(value=source))
                ]
            )
            
            result = self.client.delete(
                collection_name=collection_name,
                points_selector=filter_condition,
            )
            
            deleted_count = getattr(result, 'status', None)
            if deleted_count is None:
                docs = self._get_documents_by_source(collection_name, source)
                deleted_count = len(docs)
            
            logging.info(f"🗑️ Deleted documents for source: {source}")
            return deleted_count if isinstance(deleted_count, int) else 0
        except Exception as e:
            logging.warning(f"⚠️ Failed to delete documents for source {source}: {e}")
            return 0

    @override
    def add_documents(self, documents: List[Document]) -> List[str]:
        if not documents:
            return []
        logging.info(
            f"⏳ Adding {len(documents)} document chunks to Qdrant collection '{self.collection_name}'..."
        )
        ids = self._add_to_collection(self.collection_name, documents)
        self._update_bm25(documents)
        logging.info("✅ Documents successfully added.")
        return ids

    @override
    def add_class_documents(self, documents: List[Document]) -> List[str]:
        if not documents:
            return []
        logging.info(
            f"⏳ Adding {len(documents)} class documents to Qdrant collection '{self._classes_collection_name}'..."
        )
        ids = self._add_to_collection(self._classes_collection_name, documents)
        logging.info("✅ Class documents successfully added.")
        return ids

    @override
    def delete_documents_by_source(self, source: str) -> int:
        """Delete all documents from the main collection where metadata.source == source."""
        docs_to_remove = self._get_documents_by_source(self.collection_name, source)
        if docs_to_remove:
            self._remove_from_bm25(docs_to_remove)
        
        return self._delete_by_source(self.collection_name, source)

    @override
    def delete_class_documents_by_source(self, source: str) -> int:
        """Delete all class documents where metadata.source == source."""
        return self._delete_by_source(self._classes_collection_name, source)

    @override
    def get_documents_by_source(self, source: str) -> List[Document]:
        """Get all documents from the main collection where metadata.source == source."""
        return self._get_documents_by_source(self.collection_name, source)

    @override
    def _semantic_search(
        self,
        question: str,
        k: int,
        filter: Optional[Dict[str, Any]],
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        target = collection_name or self.collection_name
        query_vector = self.embeddings_model.embed_query(question)

        qdrant_filter = None
        if filter:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(key=key, match=MatchValue(value=value))
                    for key, value in filter.items()
                ]
            )

        results = self.client.query_points(
            collection_name=target,
            query=query_vector,
            limit=k,
            query_filter=qdrant_filter,
        ).points

        docs = []
        for hit in results:
            payload = hit.payload or {}
            page_content = payload.pop("page_content", "")
            docs.append(Document(page_content=page_content, metadata=payload))
        return docs

    @override
    def similarity_search_class(
        self,
        question: str,
        k: int = 5,
        filter: Optional[Dict[str, str]] = None,
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        if collection_name:
            target = f"{collection_name}_classes"
        else:
            target = self._classes_collection_name
        return self._semantic_search(question, k, filter, target)

    @override
    def get_available_collections(self) -> List[str]:
        try:
            return [c.name for c in self.client.get_collections().collections]
        except Exception as e:
            logging.error(f"Error listing Qdrant collections: {e}")
            return []

    @override
    def _clear_collection(self) -> None:
        """
        Clear all documents from the main collection.

        For Qdrant, we delete and recreate the collection to ensure
        all old data is removed.
        """
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            logging.info(f"Deleted main collection: {self.collection_name}")
        except Exception as e:
            logging.warning(f"Collection {self.collection_name} may not exist: {e}")

        self._ensure_collection(self.collection_name)
        logging.info(f"Recreated main collection: {self.collection_name}")

    @override
    def _clear_class_collection(self) -> None:
        """
        Clear all documents from the class collection.

        For Qdrant, we delete and recreate the collection to ensure
        all old data is removed.
        """
        try:
            self.client.delete_collection(collection_name=self._classes_collection_name)
            logging.info(f"Deleted class collection: {self._classes_collection_name}")
        except Exception as e:
            logging.warning(f"Collection {self._classes_collection_name} may not exist: {e}")

        self._ensure_collection(self._classes_collection_name)
        logging.info(f"Recreated class collection: {self._classes_collection_name}")
