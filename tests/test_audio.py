from pydub import AudioSegment

from core import transcriber
from utils import audio_processor


def make_wav(path, seconds):
    AudioSegment.silent(duration=seconds * 1000, frame_rate=16000).export(path, format="wav")
    return str(path)


def test_audio_is_split_into_ten_minute_chunks(tmp_path):
    chunks = audio_processor.chunk_audio(make_wav(tmp_path / "a.wav", 25 * 60))
    assert [round(len(AudioSegment.from_wav(c)) / 60000) for c in chunks] == [10, 10, 5]


def test_sarvam_pieces_stay_under_the_limit_and_keep_order(tmp_path, monkeypatch):
    lengths = []

    def fake_send(path):
        lengths.append(len(AudioSegment.from_wav(path)) / 1000)
        return f"part{len(lengths)}"

    monkeypatch.setattr(transcriber, "SARVAM_API_KEY", "test")
    monkeypatch.setattr(transcriber, "_send_to_sarvam", fake_send)
    text = transcriber.transcribe_chunk_sarvam(make_wav(tmp_path / "a.wav", 60))
    assert lengths == [25, 25, 10]
    assert text == "part1 part2 part3"
    assert len(list(tmp_path.iterdir())) == 1  # temporary pieces removed


def test_language_selects_the_engine(monkeypatch):
    monkeypatch.setattr(transcriber, "transcribe_chunk_sarvam", lambda p: "sarvam")
    monkeypatch.setattr(transcriber, "transcribe_chunk_whisper", lambda p: "whisper")
    assert transcriber.transcribe_all(["a", "b"], "english") == "whisper whisper"
    assert transcriber.transcribe_all(["a"], "Hinglish") == "sarvam"


def test_youtube_audio_is_normalised_like_uploads(monkeypatch):
    monkeypatch.setattr(audio_processor, "download_youtube_audio", lambda url: "raw.wav")
    monkeypatch.setattr(audio_processor, "convert_to_wav", lambda path: f"16k:{path}")
    monkeypatch.setattr(audio_processor, "chunk_audio", lambda path: [path])
    assert audio_processor.process_input("https://youtu.be/x") == ["16k:raw.wav"]
