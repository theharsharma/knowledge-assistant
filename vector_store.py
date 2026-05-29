from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(chunks):
    """Convert chunks to embeddings (local sentence-transformers) and store in FAISS."""
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=_get_embeddings(),
    )

    vector_store.save_local("faiss_index")
    print("Vector store created and saved.")
    return vector_store


def load_vector_store():
    """Load existing vector store from disk."""
    return FAISS.load_local(
        "faiss_index",
        _get_embeddings(),
        allow_dangerous_deserialization=True,
    )
