# gradio_app.py

import gradio as gr
import os
import sys


#  (ingest.py, query_engine.py, config.py) इस फ़ोल्डर में हैं
from query_engine import answer_question
from ingest import ingest_documents 
from config import DOCUMENTS_DIR, VECTOR_DB_PATH, EMBEDDING_MODEL

# ------------------------------------
# 1. main RAG fucntiom(Gradio )
# ------------------------------------

def rag_query_interface(query: str) -> str:
    """
    Takes a question from Gradio,calls the RAG engine,and formats the final response.
    """
    if not query.strip():
        return "Please enter a question."

    try:
        # query_engine.py 
        answer, sources = answer_question(query)

        
        if "Error:" in answer or sources == ["System Error"]:
            return f"❌ Error: {answer}"

        # Format the response
        source_list = "\n- " + "\n- ".join(sources)
        
        formatted_response = f"""
        **Answer:**
        {answer}
        
        ---
        
        **Sources Used:**
        {source_list}
        """
        return formatted_response

    except Exception as e:
        
        return f"❌ An unexpected application error occurred: {e}"

# ------------------------------------
# 2. Indexing Function(Gradio Button)
# ------------------------------------

def run_ingestion_interface() -> str:
    """
    Run the document ingestion process and report the status
    """
    try:
        # Ensure old index files are removed before re-creating
        faiss_path = VECTOR_DB_PATH + ".index"
        metadata_path = VECTOR_DB_PATH + "_metadata.pkl"

        if os.path.exists(faiss_path):
             os.remove(faiss_path)
        if os.path.exists(metadata_path):
             os.remove(metadata_path)

        # ingest.py call
        ingest_documents()
        
        return "✅ Ingestion Complete! Vector store successfully built and ready for questions."
    except Exception as e:
        return f"❌ Ingestion Failed: {e}. Please check your documents or API key."


# ------------------------------------
# 3. Gradio Interface
# ------------------------------------

# Title and description
title = "📑 RAG System for Financial Documents (Gemini & FAISS)"
description = (
    "Enter a question about the financial documents located in the `financial_docs` folder. "
    "The system retrieves relevant text chunks using Sentence Transformers/FAISS and generates an answer using the Gemini API. "
    "**Before asking, click 'Run Ingestion' if this is the first time running or if you added new documents.**"
)

# Gradio ui layput
with gr.Blocks(title=title) as demo:
    gr.Markdown(f"## {title}")
    gr.Markdown(description)

    # 1. Indexing section
    with gr.Row():
        ingestion_button = gr.Button("▶️ Run Document Ingestion (Index Data)", variant="primary")
        ingestion_output = gr.Textbox(
            label="Ingestion Status", 
            value="Ready to run ingestion...", 
            interactive=False, 
            lines=2
        )
    
    # 2. QnA Section
    gr.Markdown("---")
    gr.Markdown("### ❓ Ask a Question")
    
    query_input = gr.Textbox(
        label="Your Question", 
        placeholder="e.g., What was the total revenue for the year 2023?",
        
    )
    
    answer_output = gr.Textbox(
        label="Answer", 
        value="", 
        lines=10,
        interactive=False
    )
    
    submit_button = gr.Button("Submit Query", variant="secondary")

    # 4. (Event Handlers)
    
    # on clicking indexing button
    ingestion_button.click(
        fn=run_ingestion_interface,
        inputs=None,
        outputs=ingestion_output
    )

    # on clicking the submit button
    submit_button.click(
        fn=rag_query_interface,
        inputs=query_input,
        outputs=answer_output
    )

    # On prssing enter
    query_input.submit(
        fn=rag_query_interface,
        inputs=query_input,
        outputs=answer_output
    )


# ------------------------------------
# 4.Launch App
# ------------------------------------

if __name__ == "__main__":
    # For deployement,you can set shaare=True
    # For local run,use share=False
    demo.launch(share=False)
