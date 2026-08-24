from dotenv import load_dotenv

load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

data = PyPDFLoader("documentLoader/GRU.pdf")
doc = data.load()

model = ChatMistralAI(model_name="mistral-small-latest")

temp = ChatPromptTemplate.from_messages(
    [("system", "You are an AI assistant"), ("user", "{user_prompt} {data}")]
)

user_input = input("Enter your question: ")
prompt = temp.format_prompt(data=doc, user_prompt=user_input)
result = model.invoke(prompt)
print(result.content)
