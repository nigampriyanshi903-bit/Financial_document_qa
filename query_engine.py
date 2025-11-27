import os
import pickle
from typing import Tuple, List

# Importing configuration variables
from config import GEMINI_API_KEY, LLM_MODEL, EMBEDDING_MODEL, VECTOR_DB_PATH

# External libraries for RAG components
from google import genai
from sentence_transformers import SentenceTransformer
from faiss import read_index
import numpy as np

# Global variables for the RAG components (will be initialized once)
faiss_index = None
chunks_metadata = []
embedding_model = None
gemini_client = None

def initialize_rag_components():
    """Initializes the FAISS index, metadata, embedding model, and Gemini client."""
    global faiss_index, chunks_metadata, embedding_model, gemini_client
    
    if faiss_index is not None:
        return

    print(" Initializing RAG components...")
    
    index_file = VECTOR_DB_PATH + ".index"
    metadata_file = VECTOR_DB_PATH + "_metadata.pkl"

    # 1. Load FAISS Index and Metadata
    try:
        faiss_index = read_index(index_file)
        
        with open(metadata_file, "rb") as f:
            # Metadata structure: list of {'text': chunk_content, 'source': filename}
            chunks_metadata = pickle.load(f) 
        
        print(f" FAISS Index and Metadata loaded. Total chunks: {faiss_index.ntotal}")

    except Exception as e:
        print(f" Error loading FAISS index/metadata. Indexing required. Error: {e}")
        faiss_index = None
        return

    # 2. Load Embedding Model
    try:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"Embedding Model loaded: {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"Error loading Sentence Transformer: {e}")
        embedding_model = None
        return

    # 3. Initialize Gemini Client
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print(f"Gemini Client initialized using model: {LLM_MODEL}")
    except Exception as e:
        print(f"Error initializing Gemini Client: {e}")
        gemini_client = None
        return

def retrieve_context(query: str, top_k: int = 5) -> Tuple[str, List[str]]:
    """
    Retrieves the most relevant document chunks based on the user's query.
    
    Returns a tuple: (concatenated_context_text, list_of_unique_source_files)
    """
    if faiss_index is None or embedding_model is None:
        raise Exception("RAG components not initialized.")
    
    # 1. Embed the query
    query_vector = embedding_model.encode([query]).astype('float32')
    
    # 2. Search the FAISS index for top_k matches
    D, I = faiss_index.search(query_vector, top_k) 
    
    # 3. Aggregate retrieved chunks and source information
    context_text = ""
    unique_sources = set()
    
    for rank_index in I[0]:
        if rank_index < 0: 
            continue
            
        chunk_info = chunks_metadata[rank_index]
        
        # Add the chunk text to the context
        context_text += chunk_info['text'] + "\n---\n"
        
        # Add the source file name
        unique_sources.add(chunk_info['source'])

    return context_text, list(unique_sources)

def answer_question(query: str) -> Tuple[str, List[str]]:
    """
    Retrieves context and uses Gemini to generate a final answer.
    
    Returns a tuple: (answer_text, list_of_source_files)
    """
    # 1. Ensure components are ready
    initialize_rag_components()
    
    if faiss_index is None or gemini_client is None:
        return "System is not ready. Please run data ingestion (indexing) first.", []

    # 2. Retrieve context
    context, sources = retrieve_context(query)
    
    if not context.strip():
        return "No relevant information found in the financial documents.", []

    # 3. Construct the RAG Prompt
    rag_prompt = f"""
    You are an expert financial analyst. Your task is to answer the user's QUESTION based ONLY on the provided CONTEXT. 
    If the context does not contain the answer, state clearly that the information is not available in the documents. 
    Focus on summarizing key findings, sentiment (if applicable), and specific data points.

    CONTEXT (Retrieved from financial documents):
    ---
    {context}
    ---
    
    USER'S QUESTION: "{query}"

    Please provide a concise, factual answer, formatted nicely for readability.
    """
    
    # 4. Call Gemini API - IMPORTANT FIX: Removed 'temperature' and other unnecessary args
    try:
        response = gemini_client.models.generate_content(
            model=LLM_MODEL,
            contents=rag_prompt
            # Removed unexpected arguments like temperature, max_output_tokens, etc.
        )
        return response.text, sources
    
    except Exception as e:
        # Re-raise the exception for app.py to handle (e.g., APIError)
        raise e


