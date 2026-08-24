from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

embeddingModel = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


docs = [
    Document(
        page_content="Ai is a branch of computer science that aims to create software or machines that exhibit human-like intelligence.",
        metadata={"source": "test"},
    ),
    Document(
        page_content="Machine learning is a subset of AI that focuses on the development of algorithms that allow computers to learn from and make predictions or decisions based on data.",
        metadata={"source": "test"},
    ),
    Document(
        page_content="Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and humans through natural language.",
        metadata={"source": "test"},
    ),
    Document(
        page_content="Deep learning is a subset of machine learning that uses neural networks with multiple layers to analyze complex data patterns.",
        metadata={"source": "test"},
    ),
    Document(
        page_content="pandas is a popular open-source data analysis and manipulation library for Python. It provides data structures and functions needed to work with structured data seamlessly.",
        metadata={"source": "test"},
    ),
]

vectorStore = Chroma.from_documents(
    documents=docs, embedding=embeddingModel, persist_directory="vectordbside/chroma"
)

result = vectorStore.similarity_search(query="What is AI?", k=2)
print(result[0].page_content)
