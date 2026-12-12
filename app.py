import os
import time

from dotenv import load_dotenv
from flask import Flask, render_template, request

from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt

app = Flask(__name__)

# Load environment variables from .env
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not PINECONE_API_KEY or not GEMINI_API_KEY:
    raise ValueError("PINECONE_API_KEY and GEMINI_API_KEY must be set in the .env file.")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

# Embeddings + existing Pinecone index (created earlier by store_index.py)
embeddings = download_hugging_face_embeddings()

index_name = "medical-chatbot"
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings,
)

retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# LLM and RAG chain (same model name as used in the notebook)
chatModel = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

MAX_RETRIES = 3
BACKOFF_FACTOR = 5  # seconds; multiplied by the attempt number
import traceback

def ask_with_retry(user_input: str) -> str:
    """Invoke the RAG chain, retrying only on temporary errors."""
    last_error = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = rag_chain.invoke({"input": user_input})
            return str(response["answer"])
        except Exception as e:
            traceback.print_exc()
            last_error = str(e)
            temporary = any(k in last_error for k in ("429", "503", "overloaded", "unavailable"))
            if temporary and attempt < MAX_RETRIES:
                time.sleep(BACKOFF_FACTOR * attempt)
            else:
                break
    return f"Sorry, something went wrong: {last_error[:200]}"



@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form["msg"]
    print("User:", msg)
    answer = ask_with_retry(msg)
    print("Bot:", answer)
    return answer


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
    







