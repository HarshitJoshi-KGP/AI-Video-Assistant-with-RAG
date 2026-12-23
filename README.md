# AI Video Assistant with RAG

[![tests](https://github.com/HarshitJoshi-KGP/AI-Video-Assistant-with-RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/AI-Video-Assistant-with-RAG/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://nayi8hdwhc4prda9nia6pm.streamlit.app/)

Turns a YouTube link or an uploaded audio/video file into a transcript, summary,
action items, key decisions and open questions, then answers questions about it.

```
YouTube / upload -> 16 kHz mono WAV -> 10-min chunks -> Whisper (English)
                                                     -> Sarvam AI (Hinglish to English)
transcript -> map-reduce summary, action items, decisions, open questions
           -> 500-char chunks -> MiniLM embeddings -> ChromaDB -> top 4 -> Mistral
```

- **One index per video.** Each transcript gets its own Chroma collection, so an
  answer about one video never draws on another.
- **Hinglish support.** Audio is sent to Sarvam in 25-second pieces to stay under
  its 30-second limit, and comes back as English text.
- **Grounded answers.** The model is told to answer only from the retrieved
  transcript, and to say so when the answer is not there.

## Run

Install [ffmpeg](https://ffmpeg.org/download.html), then:

```
pip install -r requirements.txt
streamlit run app.py        # web app
python main.py              # command line
```

Create a `.env` file:

```
MISTRAL_API_KEY=...
SARVAM_API_KEY=...          # only for Hinglish
WHISPER_MODEL=small         # optional
```

Best run locally. The app loads PyTorch, Whisper and an embedding model, which is a tight fit for free hosting.

## Test

The tests run offline with fake models, so no API keys are needed.

```
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

- YouTube often blocks downloads from cloud servers. Run locally or upload a file.
- Transcripts have no speaker labels, so action-item owners come only from what is said.
