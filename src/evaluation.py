# src/evaluation.py
"""
Answer-quality evaluation, using RAGAs where possible.

Metrics (matching the assignment brief):
  - Faithfulness       — is the answer grounded in the retrieved context?
  - Answer Relevancy    — does the answer actually address the question?
  - Context Precision   — is the retrieved context relevant to the question?

RAGAs needs an LLM judge. Rather than requiring a separate OpenAI key, we
reuse whichever chat model the app already has configured (Groq) wrapped
via ragas' LangchainLLMWrapper, and the same local HuggingFace embeddings
used for retrieval — so evaluation works fully offline/free.

If RAGAs isn't installed, or the judge call fails for any reason (rate
limit, network, etc.), we fall back to a fast local heuristic based on
embedding cosine similarity so a single eval failure never breaks the
chat response. Callers can check the "method" field to see which path
was used.
"""

import logging
from typing import List, Dict

from src import config

logger = logging.getLogger(__name__)

_ragas_llm = None
_ragas_embeddings = None
_ragas_available = None  # tri-state: None = not checked yet


def _get_ragas_components(chat_model):
    """Lazily build (and cache) the ragas LLM/embeddings wrappers."""
    global _ragas_llm, _ragas_embeddings, _ragas_available

    if _ragas_available is False:
        return None, None

    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from src.vector_store import get_embeddings

        if _ragas_llm is None:
            _ragas_llm = LangchainLLMWrapper(chat_model)
        if _ragas_embeddings is None:
            _ragas_embeddings = LangchainEmbeddingsWrapper(get_embeddings())

        _ragas_available = True
        return _ragas_llm, _ragas_embeddings
    except Exception:
        logger.warning("RAGAs not available — falling back to heuristic evaluation.", exc_info=True)
        _ragas_available = False
        return None, None


def _evaluate_with_ragas(question: str, answer: str, contexts: List[str], chat_model) -> Dict:
    from ragas import SingleTurnSample
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithoutReference

    llm, embeddings = _get_ragas_components(chat_model)
    if llm is None:
        raise RuntimeError("ragas components unavailable")

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts or [""],
    )

    faithfulness = Faithfulness(llm=llm)
    relevancy = ResponseRelevancy(llm=llm, embeddings=embeddings)
    context_precision = LLMContextPrecisionWithoutReference(llm=llm)

    scores = {
        "faithfulness": round(float(faithfulness.single_turn_score(sample)), 3),
        "answer_relevancy": round(float(relevancy.single_turn_score(sample)), 3),
        "context_precision": round(float(context_precision.single_turn_score(sample)), 3),
        "method": "ragas",
    }
    return scores


def _cosine_sim(vec_a, vec_b) -> float:
    import math

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _evaluate_with_heuristic(question: str, answer: str, contexts: List[str]) -> Dict:
    """Cheap, dependency-light approximation using the same embedding model
    already loaded for retrieval. Not as rigorous as an LLM judge, but a
    reasonable signal, and it never needs an extra network call."""
    from src.vector_store import get_embeddings

    embeddings = get_embeddings()
    contexts = contexts or [""]

    q_vec = embeddings.embed_query(question)
    a_vec = embeddings.embed_query(answer)
    ctx_vecs = embeddings.embed_documents(contexts)

    # Answer relevancy: how close is the answer to the question, semantically.
    answer_relevancy = _cosine_sim(q_vec, a_vec)

    # Faithfulness proxy: how close is the answer to its *best* supporting
    # chunk (a grounded answer should closely track at least one chunk).
    faithfulness = max(_cosine_sim(a_vec, c) for c in ctx_vecs)

    # Context precision proxy: on average, how relevant is retrieved
    # context to the question.
    context_precision = sum(_cosine_sim(q_vec, c) for c in ctx_vecs) / len(ctx_vecs)

    return {
        "faithfulness": round(max(0.0, min(1.0, faithfulness)), 3),
        "answer_relevancy": round(max(0.0, min(1.0, answer_relevancy)), 3),
        "context_precision": round(max(0.0, min(1.0, context_precision)), 3),
        "method": "heuristic",
    }


def evaluate_response(question: str, answer: str, contexts: List[str], chat_model=None) -> Dict:
    """Main entry point. Always returns a dict with faithfulness,
    answer_relevancy, context_precision, and method — never raises."""
    if not config.ENABLE_EVALUATION:
        return {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "method": "disabled"}

    if chat_model is not None:
        try:
            return _evaluate_with_ragas(question, answer, contexts, chat_model)
        except Exception:
            logger.warning("RAGAs evaluation failed, falling back to heuristic.", exc_info=True)

    try:
        return _evaluate_with_heuristic(question, answer, contexts)
    except Exception:
        logger.exception("Heuristic evaluation also failed — returning empty scores.")
        return {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "method": "unavailable"}
