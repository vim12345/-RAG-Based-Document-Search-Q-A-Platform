import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Folder to persist FAISS index
VECTOR_DB_DIR = "vector_db"

# Global in-memory vector store
_vectorstore = None

# Embedding model (FAST + CPU friendly)
_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def get_vector_store(docs=None):
    """
    Creates or loads FAISS vector store.
    If docs are provided, they are added to the DB.
    """
    global _vectorstore

    # Load existing DB
    if _vectorstore is None:
        if os.path.exists(VECTOR_DB_DIR):
            _vectorstore = FAISS.load_local(
                VECTOR_DB_DIR,
                _embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            if docs is None:
                return None
            _vectorstore = FAISS.from_documents(docs, _embeddings)
            _vectorstore.save_local(VECTOR_DB_DIR)

    # Add new documents
    if docs:
        _vectorstore.add_documents(docs)
        _vectorstore.save_local(VECTOR_DB_DIR)

    return _vectorstore


