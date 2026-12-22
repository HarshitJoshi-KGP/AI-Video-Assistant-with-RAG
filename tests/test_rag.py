import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core import rag_engine, vector_store


class WordEmbeddings(Embeddings):
    """Tiny offline embedding: one dimension per known word."""
    WORDS = ["budget", "launch", "garden", "tomato"]

    def embed_query(self, text):
        return [float(text.lower().count(w)) + 0.01 for w in self.WORDS]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(vector_store, "CHROMA_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(vector_store, "get_embeddings", WordEmbeddings)


MEETING = "The budget is final. " * 60
GARDENING = "Water the tomato garden. " * 60


def retrieve(store, query):
    return [d.page_content for d in vector_store.get_retriever(store).invoke(query)]


def test_second_video_never_retrieves_the_first():
    vector_store.build_vector_store(MEETING)
    second = vector_store.build_vector_store(GARDENING)
    # Asked about the first video's topic, only the second video's text comes back
    hits = retrieve(second, "budget")
    assert hits and all("budget" not in h for h in hits)


def test_reprocessing_the_same_video_adds_no_duplicates():
    first = vector_store.build_vector_store(MEETING)
    count = len(first.get()["ids"])
    again = vector_store.build_vector_store(MEETING)
    assert count > 1 and len(again.get()["ids"]) == count


def test_saved_index_can_be_reopened():
    vector_store.build_vector_store(MEETING)
    assert "budget" in retrieve(vector_store.load_vector_store(MEETING), "budget")[0]


def test_build_and_load_chain_answer(monkeypatch):
    monkeypatch.setattr(rag_engine, "get_llm", lambda: FakeListChatModel(responses=["yes"]))
    assert rag_engine.build_rag_chain(MEETING).invoke("Is the budget final?") == "yes"
    assert rag_engine.load_rag_chain(MEETING).invoke("Is the budget final?") == "yes"
