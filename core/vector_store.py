import hashlib

from langchain_chroma import Chroma 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

def collection_name_for(transcript: str) -> str:
    """One collection per transcript, so retrieval never mixes videos."""
    digest = hashlib.sha256(transcript.encode("utf-8")).hexdigest()
    return f"transcript_{digest[:32]}"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )

def build_vector_store(transcript : str)->Chroma:
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata = {'chunk_index' : i})
        for i,chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()
    name = collection_name_for(transcript)
    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embeddings,
        # Stable ids: processing the same video again overwrites, not duplicates
        ids=[f"{name}_{i}" for i in range(len(docs))],
        collection_name=name,
        persist_directory=CHROMA_DIR
    )

    return vector_store



def load_vector_store(transcript: str) -> Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=collection_name_for(transcript),
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store

def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )
