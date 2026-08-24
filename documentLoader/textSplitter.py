from dotenv import load_dotenv

load_dotenv()

from langchain_text_splitters import CharacterTextSplitter, TextSplitter
from langchain_community.document_loaders import TextLoader

docs = TextLoader("documentLoader/notes.txt").load()

splitter = CharacterTextSplitter(
    separator="\n",  # Use newline as the separator for splitting the text and if want to use a different separator, you can change it here for whole paragraphs or sentences, etc.
    chunk_size=1000,
    chunk_overlap=1,
)

chunks = splitter.split_documents(docs)

for i in chunks:
    print(i.page_content)
