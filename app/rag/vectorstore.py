import time
import huggingface_hub
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings
from app.services.ids import make_ids, stale_ids


settings = get_settings()

_embeddings = None
_vectorstore = None

# Pre-defined mapping for standard model dimensions
EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
}

def get_embedding_dimensions(model_name: str) -> int:
    name = (model_name or settings.embedding_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model name is not configured.")

    normalized = name.lower()
    
    # 1. Check exact match in dictionary first
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
        
    # 2. Fallback to substring matching for full model paths (e.g. 'sentence-transformers/all-MiniLM-L6-v2')
    if "text-embedding-3-small" in normalized:
        return 1536
    if "text-embedding-3-large" in normalized:
        return 3072     
    if "text-embedding-ada-002" in normalized:
        return 1536
    if "all-minilm-l6-v2" in normalized or "all-minilm-l6-v2" in normalized.replace("-", ""):
        return 384

    raise ValueError(f"Unsupported embedding model: {model_name}")

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        # Initializing local open-source transformer model on CPU
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model, 
            model_kwargs={"device": "cpu"}
        )
    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("Pinecone API key is missing")

    desired_dimension = get_embedding_dimensions(settings.embedding_model)
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info,"dimension",None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            pc.delete_index(name=settings.pinecone_index_name)
            while settings.pinecone_index_name in [x["name"] for x in pc.list_indexes()]:
                time.sleep(1)

    if settings.pinecone_index_name not in [x["name"] for x in pc.list_indexes()]:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws",region="us-east-1")
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore



def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})



def add_documents(chunks):
    ids = make_ids(chunks)
    store = get_vectorstore()
    store.add_documents(chunks, ids=ids)
    store.delete(ids=stale_ids(chunks))   # removes leftovers if a file got shorter
    return ids
