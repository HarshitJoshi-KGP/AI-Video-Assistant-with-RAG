import streamlit as st
import os
import shutil
import tempfile
from dotenv import load_dotenv

load_dotenv()  # before the imports below: they read keys when loaded

# Import your existing logic
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

# Page Configuration
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Session State Initialization ---
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'upload_dir' not in st.session_state:  # one folder per visitor: names must not collide
    st.session_state.upload_dir = tempfile.mkdtemp(prefix='video_assistant_')
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar Inputs ---
with st.sidebar:
    st.title("⚙️ Settings")
    st.info("Upload a video/audio source or provide a YouTube link to get started.")

    source_mode = st.radio("Source type", ["YouTube URL", "Upload File"], horizontal=True)

    source_input = None
    if source_mode == "YouTube URL":
        source_input = st.text_input("YouTube URL", placeholder="https://youtube.com/...")
    else:
        uploaded_file = st.file_uploader(
            "Upload a video/audio file",
            type=["mp4", "mp3", "wav", "m4a", "mov", "mkv"],
        )
        if uploaded_file is not None:
            os.makedirs(st.session_state.upload_dir, exist_ok=True)
            temp_path = os.path.join(st.session_state.upload_dir, os.path.basename(uploaded_file.name))
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            source_input = temp_path
            st.success(f"Uploaded: {uploaded_file.name}")

    language = st.selectbox("Language", ["english", "hinglish"], index=0)
    
    process_button = st.button("🚀 Process Media", use_container_width=True)
    
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# --- Main Logic Flow ---
st.title("🎥 AI Video Assistant")
st.caption("Transcribe, Summarize, and Chat with your Meetings/Videos")

if process_button:
    if not source_input:
        st.error("Please provide a valid source (URL or File Path).")
    else:
        # Friendly warning if it looks like a YouTube URL
        is_youtube = "youtube.com" in source_input or "youtu.be" in source_input
        if is_youtube:
            st.warning(
                "⚠️ **YouTube (Beta):** The hosted Streamlit demo cannot download some YouTube videos "
                "because YouTube blocks requests from shared cloud servers.\n\n"
                "✅ **Run the app locally** — YouTube works perfectly there.",
                icon=None,
            )

        try:
            with st.status("🛠️ Working on your request...", expanded=True) as status:
                st.write("📥 Processing input...")
                chunks = process_input(source_input)
                
                st.write("✍️ Transcribing audio (this might take a while)...")
                transcript = transcribe_all(chunks, language)
                
                st.write("📝 Generating summary and insights...")
                title = generate_title(transcript)
                summary = summarize(transcript)
                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)
                
                st.write("🧠 Building RAG Engine...")
                rag_chain = build_rag_chain(transcript)
                
                st.session_state.chat_history = []  # old answers were about another video
                st.session_state.processed_data = {
                    "title": title,
                    "transcript": transcript,
                    "summary": summary,
                    "action_items": action_items,
                    "key_decisions": decisions,
                    "open_questions": questions,
                    "rag_chain": rag_chain,
                }
                status.update(label="✅ Processing Complete!", state="complete", expanded=False)
        except Exception as e:
            err = str(e)
            if "403" in err or "Forbidden" in err or "unable to download" in err.lower():
                st.error(
                    "❌ **YouTube blocked the download (HTTP 403).**\n\n"
                    "The hosted Streamlit demo cannot download YouTube videos because "
                    "YouTube blocks requests from shared cloud servers.\n\n"
                    "**What you can do:**\n"
                    "- ✅ Run the app locally — YouTube works perfectly there\n"
                    "- ✅ Upload an MP4/MP3/WAV file directly instead"
                )
            else:
                st.error(f"An error occurred: {e}")
        finally:
            # The transcript is all we keep. The upload is written again if they retry.
            shutil.rmtree(st.session_state.upload_dir, ignore_errors=True)

# --- Display Results ---
if st.session_state.processed_data:
    data = st.session_state.processed_data
    
    st.divider()
    st.header(f"📌 {data['title']}")

    # ── Download buttons (NEW) ──────────────────────────────────────
    dl_col1, dl_col2, _ = st.columns([1, 1, 4])
    with dl_col1:
        st.download_button(
            label="⬇️ Download Transcript",
            data=data["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )
    with dl_col2:
        summary_md = (
            f"# {data['title']}\n\n"
            f"## Summary\n{data['summary']}\n\n"
            f"## Action Items\n{data['action_items']}\n\n"
            f"## Key Decisions\n{data['key_decisions']}\n\n"
            f"## Open Questions\n{data['open_questions']}"
        )
        st.download_button(
            label="⬇️ Download Summary",
            data=summary_md,
            file_name="summary.md",
            mime="text/markdown",
        )
    # ───────────────────────────────────────────────────────────────

    # Create Tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Summary", "🔍 Key Insights", "📜 Full Transcript", "💬 Chat with Video"])
    
    with tab1:
        st.subheader("Summary")
        st.write(data['summary'])
        
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("✅ Action Items")
            st.markdown(data['action_items'])
        with col2:
            st.subheader("🔑 Key Decisions")
            st.markdown(data['key_decisions'])
            
        st.divider()
        st.subheader("❓ Open Questions")
        st.markdown(data['open_questions'])
        
    with tab3:
        st.subheader("Raw Transcription")
        st.text_area("Transcript Content", data['transcript'], height=400)
        
    with tab4:
        st.subheader("Chat with your Meeting")
        
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Ask something about the video..."):
            st.chat_message("user").markdown(prompt)
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.spinner("Thinking..."):
                response = ask_question(data['rag_chain'], prompt)
                
                with st.chat_message("assistant"):
                    st.markdown(response)
                
                st.session_state.chat_history.append({"role": "assistant", "content": response})

else:
    # Empty state
    st.info("👈 Enter a source in the sidebar and click 'Process Media' to start.")
    
    # Feature highlights
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📝 Smart Summary")
        st.write("Get a concise summary of long videos in seconds.")
    with col2:
        st.markdown("### 🎯 Key Insights")
        st.write("Automatically extract action items and decisions.")
    with col3:
        st.markdown("### 💬 Interactive Chat")
        st.write("Ask specific questions about the content using RAG.")
