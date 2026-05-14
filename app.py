import streamlit as st
import os
import shutil
import uuid
import warnings
import asyncio
import nest_asyncio
from git import Repo

# Allow async re-entry in Streamlit
nest_asyncio.apply()

# ============================================================
# INITIALIZATION
# ============================================================

@st.cache_resource
def initialize_robin():
    print("\n🚢 [SYSTEM] Initializing Robin 3.0 Engines...")
    from database import repo_vault, book_vault
    from graph import robin_app
    from memory_engine import mem_client
    from database import embeddings

    try:
        embeddings.embed_query("ping")
        print("✅ Embeddings: ONLINE")
    except Exception as e:
        print(f"⚠️ Embeddings Warning: {e}")

    return repo_vault, book_vault, robin_app, mem_client


repo_vault, book_vault, robin_app, mem_client = initialize_robin()
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Robin 3.0 | AI Architect",
    page_icon="🚢",
    layout="wide"
)

# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

def remove_readonly(func, path, _):
    os.chmod(path, 0o777)
    func(path)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:

    st.title("🚢 Robin")
    st.caption(f"Session: {st.session_state.thread_id[:8]}")

    # ==========================
    # Neural Engine
    # ==========================
    st.subheader("🧠 Neural Engine")

    brain_choice = st.selectbox(
        "Primary Brain:",
        ["Gemini 2.5 Flash (Cloud)", "Llama 3 (Local)"],
        index=0
    )
    model_id = "2" if "Gemini" in brain_choice else "1"

    st.divider()

    # ==========================
    # Vault Ingestion
    # ==========================
    st.subheader("📂 Vault Ingestion")

    # 🔗 REPO
    with st.expander("🔗 Codebase (GitHub)"):

        repo_url = st.text_input("Git URL")

        if st.button("🚀 Ingest Repo", use_container_width=True):

            if repo_url:
                with st.status("📥 Cloning Repo...") as status:

                    temp_dir = "temp_repo"

                    if os.path.exists(temp_dir):
                        shutil.rmtree(temp_dir, onerror=remove_readonly)

                    Repo.clone_from(repo_url, temp_dir)

                    from langchain_core.documents import Document
                    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

                    all_docs = []

                    for root, _, files in os.walk(temp_dir):
                        for f in files:
                            if f.endswith(('.py', '.js', '.ts', '.cpp')):
                                with open(os.path.join(root, f), 'r', encoding='utf-8', errors='ignore') as file:
                                    all_docs.append(Document(
                                        page_content=file.read(),
                                        metadata={"source": f, "type": "repo"}
                                    ))

                    splitter = RecursiveCharacterTextSplitter.from_language(
                        Language.PYTHON,
                        chunk_size=1200,
                        chunk_overlap=150
                    )

                    repo_vault.add_documents(splitter.split_documents(all_docs))

                    shutil.rmtree(temp_dir, onerror=remove_readonly)

                    status.update(label="✅ Repo Synced!", state="complete")

    # 📚 BOOKS
    with st.expander("📚 Literature & Books"):

        book_files = st.file_uploader(
            "Upload PDFs or TXT files",
            accept_multiple_files=True
        )

        if st.button("📥 Index Books", use_container_width=True):

            if book_files:
                with st.status("📚 Processing Literature...") as status:

                    from langchain_community.document_loaders import PyPDFLoader
                    from langchain_text_splitters import RecursiveCharacterTextSplitter
                    from langchain_core.documents import Document

                    docs = []
                    os.makedirs("data/literature", exist_ok=True)

                    for f in book_files:

                        path = os.path.join("data/literature", f.name)

                        with open(path, "wb") as b:
                            b.write(f.getbuffer())

                        if f.name.endswith(".pdf"):
                            docs.extend(PyPDFLoader(path).load())
                        else:
                            docs.append(Document(
                                page_content=f.read().decode("utf-8", errors="ignore"),
                                metadata={"source": f.name, "type": "literature"}
                            ))

                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1500,
                        chunk_overlap=200
                    )

                    book_vault.add_documents(splitter.split_documents(docs))

                    status.update(label="✅ Literature Indexed!", state="complete")

    # 👤 PERSONAL MEMORY
    with st.expander("👤 Personal Context"):

        p_files = st.file_uploader(
            "Upload Personal Notes (PDF/TXT)",
            accept_multiple_files=True,
            key="personal_upload"
        )

        if st.button("🧠 Sync Memories", use_container_width=True):

            with st.status("🔐 Syncing Personal Data...") as status:

                from ingest_personal_data import run_direct_ingest
                run_direct_ingest()

                if p_files:
                    from ingest_personal_files import ingest_p_files
                    ingest_p_files(p_files)

                status.update(label="✅ Memories Synced!", state="complete")

    st.divider()

    # ==========================
    # Tools Viewer
    # ==========================
    with st.expander("🧰 Available Tools"):

        st.markdown("""
- 📂 **list_directory(path)**
- 📄 **read_file(path)**
- ✍️ **write_file(path, content)**
- 🌍 **web_search(query)**
- 📰 **get_latest_news(source)**
- 🔊 **speak(text)**
""")

    st.divider()

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
# ============================================================
# MAIN CHAT UI
# ============================================================

st.title("🚢 Robin")
st.caption(f"Engine: **{brain_choice}**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🚢"):
        st.markdown(msg["content"])

# ============================================================
# CHAT EXECUTION (STREAMING VERSION)
# ============================================================

if prompt := st.chat_input("Ask Robin..."):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🚢"):

        placeholder = st.empty()
        response_container = {"text": ""}

        with st.status("🧠 Robin thinking...", expanded=True) as status:

            try:

                async def stream_response():

                    config = {
                        "configurable": {
                            "thread_id": st.session_state.thread_id
                        }
                    }

                    async for msg, metadata in robin_app.astream(
                        {
                            "messages": [("user", prompt)],
                            "model_choice": model_id
                        },
                        config=config,
                        stream_mode="messages"
                    ):

                        current_node = metadata.get("langgraph_node")

                        # 🔥 IMPORTANT FIX:
                        # Stream BOTH oracle and specialist
                        if current_node in ["oracle", "specialist"]:
                            if hasattr(msg, "content") and msg.content:
                                response_container["text"] += msg.content
                                placeholder.markdown(response_container["text"])

                asyncio.run(stream_response())

                status.update(label="✅ Complete", state="complete")

            except Exception as e:
                response_container["text"] = f"❌ Error: {e}"
                status.update(label="❌ Failure", state="error")

        st.session_state.messages.append({
            "role": "assistant",
            "content": response_container["text"]
        })