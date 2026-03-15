import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from models.embeddings import get_embedding_model

VECTOR_STORE_DIR = "vector_store"

def process_document(file_path):
    """
    Processes a document (PDF or TXT) and creates a vector store index.
    Returns the vector store instance.
    """
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        raise ValueError("Unsupported file format. Please upload a PDF or TXT file.")
        
    documents = loader.load()
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    
    # Get embedding model from models/embeddings.py
    embeddings = get_embedding_model()
    
    # Create vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save vector store locally
    vectorstore.save_local(VECTOR_STORE_DIR)
    
    return vectorstore

def get_rag_context(query, k=3):
    """
    Retrieves context for a given query using the local vector store.
    """
    if not os.path.exists(VECTOR_STORE_DIR):
        return ""
        
    try:
        embeddings = get_embedding_model()
        vectorstore = FAISS.load_local(VECTOR_STORE_DIR, embeddings, allow_dangerous_deserialization=True)
        
        # Retrieve relevant chunks
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(query)
        
        if not docs:
            return ""
            
        context = "\n\n".join([f"Document snippet:\n{doc.page_content}" for doc in docs])
        return context
    except Exception as e:
        print(f"Error retrieving RAG context: {e}")
        return ""

def clear_vector_store():
    """Removes the local vector store directory to start fresh."""
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        return True
    return False
