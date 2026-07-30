from dataclasses import dataclass
from typing import Dict, List

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from app.config import CHROMA_PERSIST_DIR, OPENAI_API_KEY, QDRANT_URL, VECTOR_DB

EMBEDDING_MODEL = 'text-embedding-3-small'
EMBEDDING_DIM = 1024


@dataclass
class DocumentData:
    content: str
    metadata: Dict[str, str]


def _get_chroma_client():
    settings = Settings(persist_directory=CHROMA_PERSIST_DIR, is_persistent=True)
    return chromadb.Client(settings=settings)


def _get_chroma_collection(collection_name: str):
    client = _get_chroma_client()
    embedding_fn = OpenAIEmbeddingFunction(api_key=OPENAI_API_KEY, model_name=EMBEDDING_MODEL)
    return client.get_or_create_collection(name=collection_name, embedding_function=embedding_fn)


def _ensure_qdrant_client():
    client = QdrantClient(url=QDRANT_URL)
    try:
        client.set_model(EMBEDDING_MODEL)
    except Exception:
        pass
    return client


def _ensure_qdrant_collection(client: QdrantClient, collection_name: str):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def create_vector_store(documents: List[DocumentData], collection_name: str = 'default') -> None:
    if VECTOR_DB == 'qdrant':
        client = _ensure_qdrant_client()
        _ensure_qdrant_collection(client, collection_name)
        points = [
            PointStruct(
                id=str(idx),
                vector=None,
                payload={
                    'document': document.content,
                    **document.metadata,
                },
            )
            for idx, document in enumerate(documents)
        ]
        client.upsert(collection_name=collection_name, points=points)
        return

    collection = _get_chroma_collection(collection_name)
    ids = [str(idx) for idx in range(len(documents))]
    texts = [document.content for document in documents]
    metadatas = [document.metadata for document in documents]
    collection.add(ids=ids, documents=texts, metadatas=metadatas)


class ChromaStoreWrapper:
    def __init__(self, collection):
        self.collection = collection

    def similarity_search(self, query: str, k: int = 5):
        result = self.collection.query(query_texts=[query], n_results=k, include=['documents', 'metadatas', 'distances'])
        documents = []
        for doc, meta, dist in zip(result['documents'][0], result['metadatas'][0], result['distances'][0]):
            documents.append({'page_content': doc, 'metadata': meta or {}, 'score': float(dist) if dist is not None else 0.0})
        return documents

    def similarity_search_with_score(self, query: str, k: int = 5):
        results = self.similarity_search(query, k)
        return [(doc, doc['score']) for doc in results]


class QdrantStoreWrapper:
    def __init__(self, client: QdrantClient, collection_name: str):
        self.client = client
        self.collection_name = collection_name

    def similarity_search(self, query: str, k: int = 5):
        result = self.client.query(collection_name=self.collection_name, query_text=query, limit=k, with_payload=['document'])
        return _parse_qdrant_result(result)

    def similarity_search_with_score(self, query: str, k: int = 5):
        return [(item, float(getattr(item, 'score', 0.0) if getattr(item, 'score', None) is not None else 0.0)) for item in self.client.query(collection_name=self.collection_name, query_text=query, limit=k, with_payload=['document'])]


def load_vector_store(collection_name: str = 'default'):
    if VECTOR_DB == 'qdrant':
        client = _ensure_qdrant_client()
        _ensure_qdrant_collection(client, collection_name)
        return QdrantStoreWrapper(client, collection_name)
    return ChromaStoreWrapper(_get_chroma_collection(collection_name))


def vector_search(query: str, k: int = 5, collection_name: str = 'default') -> List[Dict[str, str]]:
    store = load_vector_store(collection_name)
    docs = store.similarity_search(query, k=k)
    return docs


def keyword_vector_hybrid_search(query: str, k: int = 5, collection_name: str = 'default') -> List[Dict[str, str]]:
    store = load_vector_store(collection_name)
    def _extract_doc_fields(doc):
        if isinstance(doc, dict):
            return doc.get('page_content', ''), doc.get('metadata', {})
        return getattr(doc, 'page_content', ''), getattr(doc, 'metadata', {})

    if hasattr(store, 'similarity_search_with_score'):
        scored_results = store.similarity_search_with_score(query, k=k)
        query_tokens = [token for token in query.lower().split() if len(token) > 3]
        reranked = []
        for doc, score in scored_results:
            page_content, metadata = _extract_doc_fields(doc)
            text = (page_content or '').lower()
            keyword_hits = sum(text.count(token) for token in query_tokens)
            hybrid_score = score - keyword_hits * 0.01
            reranked.append((hybrid_score, doc, score, keyword_hits))
        reranked.sort(key=lambda row: row[0])
        return [
            {
                'page_content': _extract_doc_fields(doc)[0],
                'metadata': _extract_doc_fields(doc)[1],
                'score': score,
                'keyword_hits': keyword_hits,
            }
            for _, doc, score, keyword_hits in reranked
        ]
    docs = store.similarity_search(query, k=k)
    return [
        {
            'page_content': _extract_doc_fields(doc)[0],
            'metadata': _extract_doc_fields(doc)[1],
            'score': 0.0,
            'keyword_hits': 0,
        }
        for doc in docs
    ]
