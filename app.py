import gradio as gr
from src.rag_ollama import rag_answer

TENANTS = ["tenant_a", "tenant_b"]
CHANNELS = ["web_chat", "whatsapp", "email"]
YES_SET = {"yes", "y", "yeah", "yep", "ok", "okay", "sure"}

def chat_fn(message, history, tenant, channel, state):
    msg = (message or "").strip()
    if not msg:
        return "", history, state

    # Initialize state
    if state is None:
        state = {"pending": None, "topic": None}

    # Initialize history in MESSAGES format
    # history must be a list of {"role": "...", "content": "..."}
    if history is None:
        history = []

    # SLOT: expecting digits
    if state.get("pending") == "order_or_tracking" and msg.isdigit():
        rewritten = f"where is my order track delivery order number {msg}"
        bot = rag_answer(
            tenant_id=tenant,
            channel=channel,
            user_text=rewritten,
            model="llama3.1",
            k=2,
        )
        state["pending"] = None

        history = history + [
            {"role": "user", "content": msg},
            {"role": "assistant", "content": bot},
        ]
        return "", history, state

    # CONFIRM: yes
    if msg.lower() in YES_SET and state.get("topic"):
        rewritten = f"{state['topic']} confirmed yes"
        bot = rag_answer(
            tenant_id=tenant,
            channel=channel,
            user_text=rewritten,
            model="llama3.1",
            k=2,
        )
        history = history + [
            {"role": "user", "content": msg},
            {"role": "assistant", "content": bot},
        ]
        return "", history, state

    # Normal RAG
    bot = rag_answer(
        tenant_id=tenant,
        channel=channel,
        user_text=msg,
        model="llama3.1",
        k=2,
    )

    # Update state heuristics
    bot_l = bot.lower()
    msg_l = msg.lower()

    if ("order number" in bot_l) or ("tracking number" in bot_l):
        state["pending"] = "order_or_tracking"
        state["topic"] = "order tracking"

    if "refund" in msg_l:
        state["topic"] = "refund policy"
    elif "cancel" in msg_l or "cancellation" in msg_l:
        state["topic"] = "service cancellation"
    elif "delivery" in msg_l or "where is my order" in msg_l or "track" in msg_l:
        state["topic"] = "order tracking"
    elif "payment" in msg_l:
        state["topic"] = "payment issue"

    history = history + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": bot},
    ]
    return "", history, state


with gr.Blocks() as demo:
    gr.Markdown("# Multi-tenant Omnichannel RAG Support Bot (Chroma + Ollama)")

    with gr.Row():
        tenant = gr.Dropdown(choices=TENANTS, value="tenant_a", label="Tenant")
        channel = gr.Dropdown(choices=CHANNELS, value="web_chat", label="Channel")

    state = gr.State({"pending": None, "topic": None})

    # IMPORTANT: In Gradio 6.x, set messages mode explicitly
    chatbot = gr.Chatbot(label="Chat")

    msg = gr.Textbox(placeholder="Ask a support question...", label="Message")
    send = gr.Button("Send")

    send.click(chat_fn, inputs=[msg, chatbot, tenant, channel, state], outputs=[msg, chatbot, state])
    msg.submit(chat_fn, inputs=[msg, chatbot, tenant, channel, state], outputs=[msg, chatbot, state])

demo.launch(share=True)
