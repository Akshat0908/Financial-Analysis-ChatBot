import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():
    """
    Initialize and return the embedding model.
    We use HuggingFace sentence transformers for local, free embeddings.
    """
    try:
        # Using a reliable and fast embedding model
        model_name = "all-MiniLM-L6-v2"
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        return embeddings
    except Exception as e:
        raise RuntimeError(f"Failed to initialize embedding model: {str(e)}")
