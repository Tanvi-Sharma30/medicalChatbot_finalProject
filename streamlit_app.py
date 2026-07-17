# streamlit_app.py
"""
Streamlit front-end for the Smart Research Assistant — a lighter,
"Streamlit/Gradio" alternative to the Flask UI in app.py, using the exact
same RAG core (src/vector_store.py, src/ingest.py, src/evaluation.py,
src/prompt.py) so behaviour is identical, just a different interface.

Run with:
    streamlit run streamlit_app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from src import config
from src.prompt import get_system_prompt, CONTEXTUALIZE_QUESTION_PROMPT
from src.vector_store import create_or_load_vectorstore
from src import ingest
from src import evaluation

load_dotenv()

st.set_page_config(page_title="Smart Research Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Connecting to the knowledge base...")
def get_vectorstore():
    return create_or_load_vectorstore()


@st.cache_resource(show_spinner="Warming up the language model...")
def get_chat_model():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is not set. Add it to your .env file before starting the app.")
        st.stop()
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, api_key=api_key)


def build_chain(vectorstore, chat_model):
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": config.RETRIEVAL_K})

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_QUESTION_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(chat_model, retriever, contextualize_prompt)

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", get_system_prompt()),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    qa_chain = create_stuff_documents_chain(chat_model, answer_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


vectorstore = get_vectorstore()
chat_model = get_chat_model()

if "chain" not in st.session_state:
    st.session_state.chain = build_chain(vectorstore, chat_model)
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "sources", "eval_scores"}
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []  # LangChain HumanMessage/AIMessage, for the retriever

# --- Sidebar: config + document upload ---------------------------------------
with st.sidebar:
    st.header("📚 Smart Research Assistant")
    st.caption(f"Persona: **{config.ASSISTANT_PERSONA}** · Vector backend: **{config.VECTOR_BACKEND}**")

    st.subheader("Add a document")
    uploaded_file = st.file_uploader("PDF, TXT, or MD", type=["pdf", "txt", "md"])
    if uploaded_file is not None and st.button("Ingest document"):
        with st.spinner("Chunking, embedding, and upserting..."):
            suffix = "." + uploaded_file.name.rsplit(".", 1)[-1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=config.UPLOAD_DIR) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name
            try:
                result = ingest.ingest_files([tmp_path], store=vectorstore)
                st.session_state.chain = build_chain(vectorstore, chat_model)  # refresh retriever
                st.success(result["message"])
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.lc_history = []
        st.rerun()

# --- Main chat area ------------------------------------------------------------
st.title("Ask your documents")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("sources"):
                with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        page = f" · p.{s['page']}" if s.get("page") else ""
                        st.markdown(f"**{s['source']}{page}**  \n{s['snippet']}")
            scores = msg.get("eval_scores") or {}
            if scores.get("faithfulness") is not None:
                c1, c2, c3 = st.columns(3)
                c1.metric("Faithfulness", scores["faithfulness"])
                c2.metric("Answer Relevancy", scores["answer_relevancy"])
                c3.metric("Context Precision", scores["context_precision"])
                st.caption(f"Scoring method: {scores.get('method')}")

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating an answer..."):
            response = st.session_state.chain.invoke(
                {"input": question, "chat_history": st.session_state.lc_history}
            )
            answer = response["answer"]
            context_docs = response.get("context", [])

            sources = [
                {
                    "source": os.path.basename(doc.metadata.get("source", "unknown")),
                    "page": (doc.metadata["page"] + 1) if isinstance(doc.metadata.get("page"), int) else None,
                    "snippet": doc.page_content.strip().replace("\n", " ")[:240],
                }
                for doc in context_docs
            ]
            eval_scores = evaluation.evaluate_response(
                question=question,
                answer=answer,
                contexts=[d.page_content for d in context_docs],
                chat_model=chat_model,
            )

        st.markdown(answer)
        if sources:
            with st.expander(f"📚 Sources ({len(sources)})"):
                for s in sources:
                    page = f" · p.{s['page']}" if s.get("page") else ""
                    st.markdown(f"**{s['source']}{page}**  \n{s['snippet']}")
        if eval_scores.get("faithfulness") is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Faithfulness", eval_scores["faithfulness"])
            c2.metric("Answer Relevancy", eval_scores["answer_relevancy"])
            c3.metric("Context Precision", eval_scores["context_precision"])
            st.caption(f"Scoring method: {eval_scores.get('method')}")

    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": sources, "eval_scores": eval_scores,
    })
    st.session_state.lc_history.append(HumanMessage(content=question))
    st.session_state.lc_history.append(AIMessage(content=answer))
    if len(st.session_state.lc_history) > 12:
        del st.session_state.lc_history[: len(st.session_state.lc_history) - 12]
