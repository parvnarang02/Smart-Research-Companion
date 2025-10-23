# chat_ui.py
import streamlit as st
from pathlib import Path
from langchain.schema import HumanMessage, AIMessage, SystemMessage

from llm_rag import LLMRAGHandler
from conversation import ConversationManager

# Folder for saving uploaded PDFs
UPLOAD_DIR = Path("uploaded_pdfs")
UPLOAD_DIR.mkdir(exist_ok=True)

def process_new_pdfs(uploaded_files):
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()

    for file in uploaded_files:
        if file.name in st.session_state.processed_files:
            continue

        save_path = UPLOAD_DIR / file.name
        with save_path.open("wb") as f:
            f.write(file.read())
        st.sidebar.success(f"{file.name} saved.")

        with st.spinner(f"{file.name} is processed..."):
            st.session_state.llm.add_pdf_to_context(save_path)
        st.session_state.processed_files.add(file.name)
        st.sidebar.success(f"{file.name} was indexed.")
    st.rerun()


conversation_manager = ConversationManager()

st.set_page_config(page_title="RAG Chatbot")
st.title("🤖 Chat with your PDFs 📄")

# Initialization
if "llm" not in st.session_state:
    st.session_state.llm = LLMRAGHandler()

# Load saved conversation
saved_conversation = conversation_manager.load()
if saved_conversation:
    cleaned_history = []
    for m in saved_conversation:
        # 🧹 Handle legacy dict entries
        if isinstance(m, dict):
            role = m.get("type") or m.get("role") or "assistant"
            content = str(m.get("content", ""))
            if role == "human" or role == "user":
                cleaned_history.append(HumanMessage(content=content))
            elif role == "system":
                cleaned_history.append(SystemMessage(content=content))
            else:
                cleaned_history.append(AIMessage(content=content))
        else:
            cleaned_history.append(m)
    st.session_state.llm.history = cleaned_history

if "processed_files" not in st.session_state:
    st.session_state.processed_files = {p.name for p in UPLOAD_DIR.glob("*.pdf")}

# Sidebar: existing PDFs
st.sidebar.subheader("📁 Already Saved PDFs:")
if st.session_state.processed_files:
    for pdf_path in st.session_state.processed_files:
        st.sidebar.markdown(f"- {pdf_path}")
else:
    st.sidebar.info("No PDFs uploaded yet.")

# Sidebar: Upload PDFs
st.sidebar.header("📄 Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files", type=["pdf"], accept_multiple_files=True
)
if uploaded_files:
    process_new_pdfs(uploaded_files)

# Sidebar: URLs
st.sidebar.header("🌐 Add Website URLs")
urls = st.sidebar.text_area("Enter website URLs (one per line)").splitlines()
if st.sidebar.button("📥 Add websites"):
    with st.spinner("Processing websites..."):
        st.session_state.llm.vector_store.index_websites([u for u in urls if u.strip()])
    st.sidebar.success("Websites indexed successfully.")

# Chat input
user_input = st.chat_input("Type your message...")
if user_input:
    with st.spinner("Thinking..."):
        response = st.session_state.llm.generate_response(user_input)
        conversation_manager.save(st.session_state.llm.get_history())

# Display chat messages (omit system)
for msg in st.session_state.llm.get_history():
    if isinstance(msg, SystemMessage):
        continue
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Sidebar actions
if st.sidebar.button("🗑️ Reset Conversation"):
    st.session_state.llm.reset()
    conversation_manager.clear()
    st.rerun()
