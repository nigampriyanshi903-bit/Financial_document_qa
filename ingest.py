# ingest.py - Final Stable Version

import os
import numpy as np 
import pickle 
from tqdm import tqdm 
from pypdf import PdfReader 
from faiss import write_index, IndexFlatL2 
from sentence_transformers import SentenceTransformer
from config import DOCUMENTS_DIR, VECTOR_DB_PATH, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL 

# ------------------------------------
# 1. (Text Splitter)
# ------------------------------------

def simple_text_splitter(text: str, chunk_size: int, chunk_overlap: int):
    """Splits text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
        if start < 0:
            start = 0
    return chunks

# ------------------------------------
# 2. (Main Ingestion Function)
# ------------------------------------

def ingest_documents():
    """This function is called by app.py/gradio_app.py to build the vectore store"""
    print("--- Starting Document Ingestion Process ---")

    all_chunks = []
    # 1. Read all PDF files and extract text
    for filename in os.listdir(DOCUMENTS_DIR):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(DOCUMENTS_DIR, filename)
            print(f"Processing: {filename}")
            
            try:
                # Read pdf using pypdf
                reader = PdfReader(pdf_path)
                text = ""
                for page in reader.pages:
                    extracted_text = page.extract_text()
                    if extracted_text:
                        text += extracted_text
                
                # Split text into smaller chunks
                chunks = simple_text_splitter(text, CHUNK_SIZE, CHUNK_OVERLAP)
                print(f"  -> Extracted {len(text):,} characters, created {len(chunks)} chunks.")
                
                # Store each chunk as a dictionary
                for chunk in chunks:
                    all_chunks.append({"text": chunk, "source": filename}) 
                    
            except Exception as e:
                print(f"Failed to process {filename}: {e}")

    if not all_chunks:
        print(" No documents processed. Exiting.")
        return

    # 2. Load the embedding model and generate embeddings
    print("\n--- Generating Embeddings and Building FAISS Index ---")
    
    try:
        model = SentenceTransformer(EMBEDDING_MODEL) 
    except Exception as e:
        print(f" Error loading embedding model: {e}")
        return

    texts_to_embed = [chunk['text'] for chunk in all_chunks]
    
    embeddings = model.encode(texts_to_embed, show_progress_bar=True, convert_to_numpy=True).astype('float32') 
    
    # 3. Build FAISS index and save it
    D = embeddings.shape[1]
    index = IndexFlatL2(D) 
    index.add(embeddings)
    write_index(index, VECTOR_DB_PATH + ".index")

    # 4. Save metadata (must be a list of dictionaries)
    metadata = all_chunks 
    with open(VECTOR_DB_PATH + "_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f) 

    print(f"\nIndexing Complete! FAISS Index saved to {VECTOR_DB_PATH}.index")

if __name__ == "__main__":
    ingest_documents()