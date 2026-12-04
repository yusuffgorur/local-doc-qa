# Retrieval-Augmented Generation Notes

Retrieval-Augmented Generation (RAG) combines a retrieval step with text generation.
First, documents are split into overlapping chunks and converted into numeric vectors.
When a user asks a question, the query is vectorized and compared against stored chunks using cosine similarity.
The highest-scoring chunks are passed as grounded context to a language model so answers stay faithful to the source documents.
