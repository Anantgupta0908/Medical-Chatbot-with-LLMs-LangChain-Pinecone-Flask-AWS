from typing import List

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_files(data: str) -> List[Document]:
    """Load every PDF inside the given directory and return a list of Documents
    (one Document per PDF page)."""
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    documents = loader.load()
    return documents


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """Given a list of Document objects, return a new list of Document objects
    containing only 'source' in metadata and the original page_content."""
    minimal_docs: List[Document] = []

    for doc in docs:
        src = doc.metadata.get("source")

        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src},
            )
        )

    return minimal_docs


def text_split(minimal_docs: List[Document]) -> List[Document]:
    """Split the documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=20,
    )
    texts_chunk = text_splitter.split_documents(minimal_docs)
    return texts_chunk


def download_hugging_face_embeddings() -> HuggingFaceEmbeddings:
    """Download (first run) and return the HuggingFace embedding model.
    all-MiniLM-L6-v2 produces 384-dimensional vectors, which matches the
    Pinecone index dimension used in the notebook."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings
