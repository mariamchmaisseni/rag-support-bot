from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


TENANT_DIRS = {
    "tenant_a": "./chroma_db/tenant_a",
    "tenant_b": "./chroma_db/tenant_b",
}

CHANNEL_STYLE = {
    "web_chat": "Be concise and direct. Ask at most one clarifying question.",
    "whatsapp": "Be very short and friendly. Use 1–2 short paragraphs. No long lists.",
    "email": "Be structured and professional. Use short headings and bullet points when helpful.",
}

MAX_DISTANCE = 1.0  # tune if needed

# -----------------------------
# CACHES (load heavy objects once)
# -----------------------------
_EMB = None                 # HuggingFace embeddings singleton
_VS_CACHE = {}              # tenant_id -> Chroma instance
_LLM_CACHE = {}             # model_name -> ChatOllama instance


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Load embeddings once and reuse across calls."""
    global _EMB
    if _EMB is None:
        _EMB = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _EMB


def _get_vectorstore(tenant_id: str) -> Chroma:
    """Open each tenant's Chroma DB once and reuse it."""
    if tenant_id not in _VS_CACHE:
        emb = _get_embeddings()
        _VS_CACHE[tenant_id] = Chroma(
            persist_directory=TENANT_DIRS[tenant_id],
            embedding_function=emb,
        )
    return _VS_CACHE[tenant_id]


def _get_llm(model: str) -> ChatOllama:
    """Create one Ollama client per model and reuse it."""
    if model not in _LLM_CACHE:
        _LLM_CACHE[model] = ChatOllama(model=model, temperature=0)
    return _LLM_CACHE[model]


def _build_context(results: List[Tuple[object, float]]) -> str:
    """Create a compact context block from retrieved examples."""
    blocks = []
    for i, (doc, dist) in enumerate(results, 1):
        instr = doc.page_content.strip()
        reply = (doc.metadata.get("support_reply") or "").strip()
        intent = doc.metadata.get("intent")
        category = doc.metadata.get("category")
        blocks.append(
            f"[Example {i}] distance={dist:.3f} intent={intent} category={category}\n"
            f"Customer: {instr}\n"
            f"Agent: {reply}"
        )
    return "\n\n---\n\n".join(blocks)


def rag_answer(
    tenant_id: str,
    channel: str,
    user_text: str,
    model: str = "llama3.1",
    k: int = 2,
) -> str:
    """Tenant-scoped retrieval + Ollama generation (open-source)."""
    if tenant_id not in TENANT_DIRS:
        return "Invalid tenant."
    if channel not in CHANNEL_STYLE:
        return "Invalid channel."

    # ✅ Reuse vector store + embeddings (no reload each message)
    vs = _get_vectorstore(tenant_id)

    results = vs.similarity_search_with_score(user_text, k=k)
    if not results:
        return "I couldn’t find relevant info. Can you rephrase your support question?"

    top_doc, top_dist = results[0]
    if top_dist is not None and top_dist > MAX_DISTANCE:
        return "I’m not sure I can help with that. Ask about orders, delivery, refunds, payment, or account."

    context = _build_context(results)

    system_prompt = (
    f"You are a customer support assistant for {tenant_id}. "
    f"Channel: {channel}. {CHANNEL_STYLE[channel]} "
    "Use ONLY the provided context examples to answer. "
    "Do NOT copy or quote the context, and do NOT mention 'Context examples', 'Example', or 'distance'. "
    "Output only the final answer to the user."
)


    # ✅ Reuse Ollama client (no re-init each message)
    llm = _get_llm(model)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User: {user_text}\n\nContext examples:\n{context}"),
    ]

    resp = llm.invoke(messages)
    return (resp.content or "").strip()

