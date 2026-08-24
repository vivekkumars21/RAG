from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import TextLoader

data = TextLoader("documentLoader/notes.txt")
docs = data.load()

print(docs)
