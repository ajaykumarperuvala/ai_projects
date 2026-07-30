from typing import Any

try:
    import pinecone
except ImportError:
    pinecone = None

try:
    from langchain.chains import RetrievalQA
    from langchain.embeddings import OpenAIEmbeddings
    from langchain.llms.base import LLM
    from langchain.vectorstores import Chroma, Pinecone, Qdrant
    langchain_available = True
except Exception:
    RetrievalQA = None
    OpenAIEmbeddings = None
    LLM = None
    Chroma = None
    Pinecone = None
    Qdrant = None
    langchain_available = False

from qdrant_client import QdrantClient
from app.config import CHROMA_PERSIST_DIR, MODEL_PROVIDER, PINECONE_API_KEY, PINECONE_ENV, PINECONE_INDEX, QDRANT_URL, VECTOR_DB
from app.llm_client import call_llm


if langchain_available:
    class AppLangChainLLM(LLM):
        @property
        def _llm_type(self) -> str:
            return 'app_langchain'

        def _call(self, prompt: str, stop: Any = None) -> str:
            return call_llm([
                {'role': 'system', 'content': 'You are a retrieval-augmented generation assistant.'},
                {'role': 'user', 'content': prompt},
            ])

        async def _acall(self, prompt: str, stop: Any = None) -> str:
            return self._call(prompt, stop=stop)

        def _identifying_params(self) -> dict:
            return {'provider': MODEL_PROVIDER}

else:
    class AppLangChainLLM:
        pass


def _get_embeddings():
    if not langchain_available:
        raise ImportError('LangChain embeddings are unavailable in this environment.')
    return OpenAIEmbeddings()


def _load_vectorstore(collection_name: str):
    if not langchain_available:
        raise ImportError('LangChain is not available in this environment.')

    embeddings = _get_embeddings()
    if VECTOR_DB == 'qdrant':
        client = QdrantClient(url=QDRANT_URL)
        return Qdrant(client=client, collection_name=collection_name, embeddings=embeddings)

    if VECTOR_DB == 'pinecone':
        if pinecone is None:
            raise ImportError('Pinecone SDK is not installed. Install pinecone to enable Pinecone vector store support.')
        pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
        index = pinecone.Index(PINECONE_INDEX)
        return Pinecone(index, embeddings, text_key='text')

    return Chroma(persist_directory=CHROMA_PERSIST_DIR, collection_name=collection_name, embedding_function=embeddings)


def answer_with_langchain(question: str, collection_name: str = 'default') -> dict:
    if not langchain_available:
        return {'text': 'LangChain support is unavailable in this environment.', 'model': 'langchain:unavailable'}

    store = _load_vectorstore(collection_name)
    chain = RetrievalQA.from_chain_type(
        llm=AppLangChainLLM(),
        chain_type='stuff',
        retriever=store.as_retriever(search_kwargs={'k': 4}),
    )
    result = chain.run(question)
    return {'text': result, 'model': f'langchain:{MODEL_PROVIDER}'}
