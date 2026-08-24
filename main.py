from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

data = TextLoader("documentLoader/notes.txt")
docs = data.load()

temp = ChatPromptTemplate.from_messages(
    [("system", "You are a AI assistant"), ("user", "{data}")]
)


model = ChatMistralAI(model_name="mistral-small-latest")
prompt = temp.format_prompt(data=docs[0].page_content)

result = model.invoke(prompt)
print(result.content)
