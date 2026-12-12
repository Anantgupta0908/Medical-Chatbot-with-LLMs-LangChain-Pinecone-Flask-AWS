import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import (
    load_pdf_files,
    filter_to_minimal_docs,
    text_split,
    download_hugging_face_embeddings,
)

# Load environment variables from .env
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found. Add it to your .env file.")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
if GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

# 1. Load, clean and split the PDFs
extracted_data = load_pdf_files(data="data")
minimal_docs = filter_to_minimal_docs(extracted_data)
texts_chunk = text_split(minimal_docs)
print(f"Loaded {len(extracted_data)} pages -> {len(texts_chunk)} chunks")

# 2. Load the embedding model (384-dimensional)
embeddings = download_hugging_face_embeddings()

# 3. Create the Pinecone index if it doesn't exist
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medical-chatbot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,  # must match the embedding model's output size
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

index = pc.Index(index_name)

# 4. Embed each chunk and upsert it into the index
docsearch = PineconeVectorStore.from_documents(
    documents=texts_chunk,
    embedding=embeddings,
    index_name=index_name,
)

print(f"Done. Chunks stored in Pinecone index '{index_name}'.")