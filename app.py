import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import create_retriever
from src.rag import create_chain, ask

project_dir = Path(__file__).resolve().parent
load_dotenv(project_dir / ".env")

st.title("Company Policy Assistant")
api_key = os.getenv("OPENAI_API_KEY")
model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
st.caption(f"Ask questions about the company policy PDF using {model_name}.")

if not api_key or api_key == "your_api_key_here":
    st.warning("Copy .env.example to .env and add your OpenAI API key.")
    st.stop()

# Build the RAG pipeline only once per session.
if "retriever" not in st.session_state:
    with st.spinner("Preparing the PDF..."):
        chunks = load_and_split(project_dir / "data" / "company_policy.pdf")
        if not chunks:
            st.error("No text found in the PDF.")
            st.stop()

        retriever = create_retriever(chunks)
        chain = create_chain(api_key, model_name)
        st.session_state.retriever = retriever
        st.session_state.chain = chain

# Store messages so they remain visible after each Streamlit rerun.
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the company policy")

if question and question.strip():
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Finding an answer..."):
            try:
                answer = ask(
                    question,
                    st.session_state.retriever,
                    st.session_state.chain,
                )
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as e:
                 st.error(f"Error: {e}")
                 print(f"ERROR DETAILS: {type(e).__name__}: {e}")
                
