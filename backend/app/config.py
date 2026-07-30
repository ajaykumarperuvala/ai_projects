import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
USE_OPENAI = os.getenv('USE_OPENAI', 'true').lower() in ('1', 'true', 'yes')
MODEL_PROVIDER = os.getenv('MODEL_PROVIDER', 'openai').lower()
HF_MODEL_NAME = os.getenv('HF_MODEL_NAME', 'gpt2')
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
VECTOR_DB = os.getenv('VECTOR_DB', 'chroma').lower()
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY', '')
PINECONE_ENV = os.getenv('PINECONE_ENV', '')
PINECONE_INDEX = os.getenv('PINECONE_INDEX', 'ai-collection')
CHROMA_PERSIST_DIR = os.getenv('CHROMA_PERSIST_DIR', '/app/data/chroma_store')
QDRANT_URL = os.getenv('QDRANT_URL', 'http://qdrant:6333')
PROMETHEUS_ENABLED = os.getenv('PROMETHEUS_ENABLED', 'true').lower() in ('1', 'true', 'yes')
MAX_CHUNK_SIZE = int(os.getenv('MAX_CHUNK_SIZE', '1000'))
CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', '200'))
