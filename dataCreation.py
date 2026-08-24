# loadpdf
# split into chunks
# convert into embeddings
# store into vector database

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
docs = PyPDFLoader("documentLoader/deeplearning.pdf").load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=10)

chunks = splitter.split_documents(docs)

embeddingModel = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorStore = Chroma.from_documents(
    documents=chunks, embedding=embeddingModel, persist_directory="chroma_db"
)
