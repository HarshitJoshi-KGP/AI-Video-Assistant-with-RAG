from pathlib import Path

from streamlit.testing.v1 import AppTest

from core import extractor, rag_engine, summarizer, transcriber
from utils import audio_processor

APP = str(Path(__file__).parent.parent / "app.py")


def test_processing_a_new_video_clears_the_old_chat(monkeypatch):
    monkeypatch.setattr(audio_processor, "process_input", lambda s: ["c"])
    monkeypatch.setattr(transcriber, "transcribe_all", lambda c, l: "transcript")
    for name in ("generate_title", "summarize"):
        monkeypatch.setattr(summarizer, name, lambda t: "text")
    for name in ("extract_action_items", "extract_key_decisions", "extract_questions"):
        monkeypatch.setattr(extractor, name, lambda t: "text")
    monkeypatch.setattr(rag_engine, "build_rag_chain", lambda t: None)

    app = AppTest.from_file(APP, default_timeout=30).run()
    app.session_state.chat_history = [{"role": "user", "content": "about video 1"}]
    app.text_input[0].set_value("https://youtu.be/video2")
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert app.session_state.processed_data["transcript"] == "transcript"
    assert app.session_state.chat_history == []
