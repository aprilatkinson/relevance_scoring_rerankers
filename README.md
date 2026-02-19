# Relevance Scoring with Rerankers

## Objective
Demonstrate how retrieval quality improves when combining:

- Vector similarity search (Chroma)
- Metadata filtering
- Cross-encoder reranking

## Architecture

1. Ingestion
   - Load EU AI Act PDFs and podcast transcripts
   - Chunk documents
   - Store embeddings in Chroma

2. Baseline Retrieval
   - similarity_search(query)

3. Metadata Filtering
   - similarity_search(query, filter={"source_type": ...})

4. Reranking
   - CrossEncoder (ms-marco-MiniLM-L-6-v2)
   - Retrieve top 25
   - Rerank and return top 5

## Key Insight

Vector search = recall  
Cross-encoder = precision  

Hybrid retrieval significantly improves relevance.

## Run

conda activate rerank311  
python main.py
