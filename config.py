import os
from dotenv import load_dotenv

# Load all environment variables from the .env file
load_dotenv()

## API & Model Settings ##
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    # Fatal error if the key is missing
    raise ValueError("GEMINI_API_KEY environment variable not set. Please check your .env file.")

# Models to be used
LLM_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # This will use the sentence-transformers library

## File & Path Settings ##
# Folder where your financial documents are stored (you must create this folder)
DOCUMENTS_DIR = "financial_docs"

# File path to save the vector store (FAISS index)
VECTOR_DB_PATH = "vector_db/faiss_index"

# Chunking parameters for RAG (important to break long documents into small pieces)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Ensure required folders exist
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(VECTOR_DB_PATH), exist_ok=True)

print(f"Configuration loaded. Documents path: {DOCUMENTS_DIR}")
