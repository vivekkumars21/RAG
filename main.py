from dotenv import load_dotenv
from langchain_core.prompts import ChatMessagePromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

retriver = vectorstore.as_retriever(
    search_type="mmr", search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)


llm = ChatMistralAI(model_name="mistral-small-2506")


from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template("""You are a helpful assistant.
Use the following pieces of context to answer the question.
If you don't know the answer, just say that you don't know,
don't try to make up an answer.

Context:
{context}

Question:
{question}
""")

print("rag system created successfully")

print("press 0 to exit")


while True:
    query = input("Enter your query:")
    if query == "0":
        break
    docs = retriver.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    response = llm.invoke(prompt.format(context=context, question=query))
    print(response.content)
