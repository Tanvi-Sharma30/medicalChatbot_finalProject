import os
import re
import uuid
import logging
from werkzeug.utils import secure_filename

from flask import Flask, render_template, jsonify, request, session
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from src import config
from src.prompt import get_system_prompt, CONTEXTUALIZE_QUESTION_PROMPT
from src.youtube_finder import get_youtube_links
from src.report_generator import generate_health_report
from src.vector_store import create_or_load_vectorstore
from src import ingest
from src import evaluation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = Flask(__name__)
# Needed for Flask's signed session cookie (used to give each visitor their
# own conversation history). Set FLASK_SECRET_KEY in production so sessions
# survive a server restart; falls back to a random key for local dev.
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")  # noqa: F841 (read directly inside youtube_finder)

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file before starting the app.")

ALLOWED_UPLOAD_EXTENSIONS = {"pdf", "txt", "md"}

# --- Build the RAG chain once at startup ---
docsearch = create_or_load_vectorstore()
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": config.RETRIEVAL_K})

chat_model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    api_key=GROQ_API_KEY,
)

# History-aware retriever: reformulates the question using prior turns
# before retrieving, so follow-ups like "what about for children?" actually
# retrieve the right chunks instead of searching for that fragment verbatim.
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

question_answer_chain = create_stuff_documents_chain(chat_model, answer_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)


def rebuild_chain():
    """Rebuild retriever/chain after new documents are ingested via /upload,
    so freshly added content is searchable without restarting the server."""
    global retriever, history_aware_retriever, rag_chain
    retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": config.RETRIEVAL_K})
    history_aware_retriever = create_history_aware_retriever(chat_model, retriever, contextualize_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)


# Per-session conversation history, keyed by a random id stored in the
# user's session cookie. This keeps different visitors' chats separate
# (the original global list mixed everyone's history together) without
# putting the full chat text inside the cookie itself.
conversation_histories: dict[str, list[dict]] = {}
# Separate, LangChain-message-typed history used purely to feed the
# history-aware retriever/answer chain (kept short to bound token usage).
chat_message_histories: dict[str, list] = {}
MAX_HISTORY_TURNS = 6


def get_history() -> list[dict]:
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return conversation_histories.setdefault(session["session_id"], [])


def get_message_history() -> list:
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return chat_message_histories.setdefault(session["session_id"], [])


def summarize_for_speech(text: str) -> str:
    """
    Extract 2-3 concise lines from the definition part of the response.
    Looks for sentences defining the term (e.g., 'is', 'are', 'refers to').
    """
    clean_text = re.sub(r"<.*?>", "", text).strip()
    sentences = re.split(r"(?<=[.!?]) +", clean_text)

    definition_sentences = [
        s for s in sentences
        if re.search(r"\b(is|are|refers to|defined as|means|can be described as)\b", s, re.IGNORECASE)
    ]

    summary = " ".join(definition_sentences[:3]) if definition_sentences else " ".join(sentences[:3])

    if len(summary) > 300:
        cutoff = summary.rfind(".")
        summary = summary[: cutoff + 1] if cutoff != -1 else summary[:300]

    return summary.strip()


def generate_custom_plan(user_input: str) -> str:
    """Generate a dynamic exercise and diet plan using the LLM. Never raises —
    returns a friendly fallback message if the LLM call fails."""
    plan_prompt = f"""
    Based on the following user query or disease: "{user_input}",
    suggest:
    1. A 4-5 line personalized exercise or physical activity plan.
    2. A 4-5 line diet and nutrition plan.
    Keep it simple, actionable, and medically safe.
    """
    try:
        plan_response = chat_model.invoke(plan_prompt)
        return plan_response.content.strip()
    except Exception:
        logger.exception("generate_custom_plan failed")
        return "Sorry, I couldn't generate a personalized plan right now — please try again shortly."


def highlight_response(text: str) -> str:
    """Bold **text** and highlight a fixed set of medical keywords."""
    text = re.sub(
        r"\*\*(.*?)\*\*",
        r"<mark style='background-color:#fff59d; font-weight:bold; color:#000; padding:2px 4px; border-radius:4px;'>\1</mark>",
        text,
    )
    text = re.sub(
        r"(?i)(\b(should|try|important|recommend|exercise|diet|plan|avoid|symptoms|treatment|definition|cause|risk|prevention|tips)\b)",
        r"<mark style='background-color:#ffeb99; font-weight:bold; color:#000; padding:2px 4px; border-radius:4px;'>\1</mark>",
        text,
    )
    return text


def format_sources(context_docs) -> list[dict]:
    """Turn the retrieved LangChain Documents into small, JSON-friendly
    source cards (file name + snippet) so the UI can show what the answer
    was actually grounded in."""
    sources = []
    for doc in context_docs or []:
        source_path = doc.metadata.get("source", "unknown")
        source_name = os.path.basename(source_path) if source_path else "unknown"
        page = doc.metadata.get("page")
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 240:
            snippet = snippet[:240].rsplit(" ", 1)[0] + "..."
        sources.append({
            "source": source_name,
            "page": (page + 1) if isinstance(page, int) else None,
            "snippet": snippet,
        })
    return sources


@app.route("/")
def index():
    return render_template("chat.html", persona=config.ASSISTANT_PERSONA, backend=config.VECTOR_BACKEND)


@app.route("/upload", methods=["POST"])
def upload():
    """Live document ingestion: user uploads a PDF/TXT/MD, it's chunked,
    embedded, and upserted into the active vector store immediately."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type '.{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"}), 400

    safe_name = secure_filename(file.filename)
    save_path = os.path.join(config.UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_name}")
    file.save(save_path)

    try:
        result = ingest.ingest_files([save_path], store=docsearch)
        rebuild_chain()
    except Exception:
        logger.exception("Ingestion failed for %s", save_path)
        return jsonify({"error": "Failed to process that file. Check server logs for details."}), 500

    return jsonify({
        "message": result["message"],
        "chunks_added": result["chunks_added"],
        "filename": safe_name,
    })


@app.route("/get", methods=["POST"])
def chat():
    user_input = request.form.get("msg", "").strip()
    if not user_input:
        return jsonify({"response": "Please type a question first.", "speech_summary": ""}), 400

    history = get_history()
    message_history = get_message_history()

    # Report request — case-insensitive, doesn't touch the LLM
    if user_input.lower() in ["generate report", "summary report"]:
        report = generate_health_report(history)
        return jsonify({"response": report, "speech_summary": report, "sources": [], "eval_scores": {}})

    # Main RAG answer, using prior turns so follow-up questions retrieve
    # and answer with the right context.
    try:
        response = rag_chain.invoke({"input": user_input, "chat_history": message_history})
        response_text = response["answer"]
        context_docs = response.get("context", [])
    except Exception:
        logger.exception("rag_chain.invoke failed")
        return jsonify({
            "response": "Sorry, I'm having trouble answering right now. Please try again in a moment.",
            "speech_summary": "",
            "sources": [],
            "eval_scores": {},
        }), 502

    sources = format_sources(context_docs)

    eval_scores = evaluation.evaluate_response(
        question=user_input,
        answer=response_text,
        contexts=[doc.page_content for doc in context_docs],
        chat_model=chat_model,
    )

    highlighted_text = highlight_response(response_text)

    youtube_links = get_youtube_links(user_input)
    youtube_section = (
        "<ul>" + "".join(
            f"<li><a href='{link}' target='_blank' style='color:#00bfff;font-weight:bold;'>{link}</a></li>"
            for link in youtube_links
        ) + "</ul>"
    ) if youtube_links else "<i>No videos found.</i>"

    health_plan = generate_custom_plan(user_input) if config.ASSISTANT_PERSONA == "medical" else None

    extra_sections = ""
    if config.ASSISTANT_PERSONA == "medical":
        extra_sections = f"""
    <b>🎥 Recommended YouTube Videos:</b><br>
    {youtube_section}<br><br>

    <b>🏋️‍♀️ & 🥗 Personalized Health Plan:</b><br>
    {health_plan}<br><br>

    <b>🏥 Health Advice:</b><br>
    If your symptoms persist or worsen, please consult a healthcare professional.
    """

    formatted_response = f"""
    <b>🧠 Information Based on Your Query:</b><br><br>
    {highlighted_text}<br><br>
    {extra_sections}
    """

    speech_summary = summarize_for_speech(response_text)

    history.append({"user": user_input, "bot": formatted_response})
    message_history.append(HumanMessage(content=user_input))
    message_history.append(AIMessage(content=response_text))
    # Bound memory so token usage/latency don't grow unbounded in long chats.
    if len(message_history) > MAX_HISTORY_TURNS * 2:
        del message_history[: len(message_history) - MAX_HISTORY_TURNS * 2]

    return jsonify({
        "response": formatted_response,
        "speech_summary": speech_summary,
        "sources": sources,
        "eval_scores": eval_scores,
    })


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    # NOTE: never run with debug=True while bound to 0.0.0.0 on a reachable
    # network — Flask's debugger allows arbitrary code execution to anyone
    # who can reach it. Keep FLASK_DEBUG unset (or "false") outside local dev.
    app.run(host="0.0.0.0", port=8081, debug=debug_mode)
