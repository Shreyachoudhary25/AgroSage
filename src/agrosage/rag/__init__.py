"""RAG (Retrieval-Augmented Generation) building blocks.

The pipeline, in order:
    pdf_loader   -> read text out of PDF pages
    chunker      -> cut page text into small overlapping pieces ("chunks")
    embedder     -> turn each chunk into a vector of numbers
    vector_store -> store vectors in FAISS and find the closest ones to a question
    pipeline     -> glue: build the index, and answer questions with sources
"""
