# RAG

A simple Retrieval-Augmented Generation (RAG) project built with Python, LangChain, ChromaDB, Hugging Face embeddings, and Mistral AI.

## Features

* Load PDF documents
* Split documents into chunks
* Generate text embeddings
* Store embeddings in ChromaDB
* Retrieve relevant documents using MMR
* Generate answers using Mistral AI
* Use retrieved context to reduce hallucinations

## Tech Stack

* Python
* LangChain
* ChromaDB
* Hugging Face
* Sentence Transformers
* Mistral AI
* PyPDF

## Project Structure

```text
RAG/
├── chroma_db/
├── documentLoader/
├── vectordbside/
├── dataCreation.py
├── main.py
├── requirements.txt
├── pyproject.toml
└── README.md
```


## How It Works

```text
PDF
 ↓
Document Loader
 ↓
Text Splitter
 ↓
Hugging Face Embeddings
 ↓
ChromaDB
 ↓
Retriever
 ↓
Mistral AI
 ↓
Answer
```

## Embedding Model

This project uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

## Future Improvements

* Add support for multiple documents
* Add a web interface
* Add chat history
* Add source citations
* Improve retrieval and reranking
* Add support for different LLMs and embedding models

## Author

**Vivek Kumar**

GitHub: https://github.com/vivekkumars21

## License

This project is for learning and experimentation.
