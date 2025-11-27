# app.py - Final, Fixed Version

import sys
import os
from ingest import ingest_documents
from query_engine import answer_question
from config import DOCUMENTS_DIR, VECTOR_DB_PATH
from google import genai 

# --------------------
# FAISS Index check
# --------------------
def check_index_exists():
    """Checks if the FAISS index file exists."""
    faiss_path = VECTOR_DB_PATH + ".index"
    metadata_path = VECTOR_DB_PATH + "_metadata.pkl"
    return os.path.exists(faiss_path) and os.path.exists(metadata_path)

# --------------------
# MAIN FUNCTION
# --------------------
def main():
    print("\n=======================================================")
    print("      Financial Document QnA System Ready!")
    print(f"      Document Folder: {DOCUMENTS_DIR}")
    print("=======================================================")

    # 1. Check whether indexing is required
    if not check_index_exists():
        print("\n--- Indexing Required ---")
        user_input = input("Do you want to run the data ingestion (indexing) process now (y/n): ")
        
        if user_input.lower() == 'y':
            ingest_documents() # performs indexing
        else:
            print("Exiting. Cannot run QnA without a vector index.")
            sys.exit()

    # 2. QnA loop
    print("\n--- Start Asking Questions ---")
    while True:
        query = input("Ask (or type 'exit'): ")
        if query.lower() == 'exit':
            break

        if not query.strip():
            continue

        try:
            # query_engine call
            answer, sources = answer_question(query)

            print("\n~~~~~~~~~~~~~~~")
            print("Answer:")
            print(answer)
            print("\nSources Used:", ", ".join(sources))
            print("~~~~~~~~~~~~~~~\n")

        except Exception as e:
            print(f"\nAn unexpected error occurred during QnA: {e}")
            break
    
    print("Thank you for using the Financial QnA System. Goodbye!")

if __name__ == "__main__":
    main()