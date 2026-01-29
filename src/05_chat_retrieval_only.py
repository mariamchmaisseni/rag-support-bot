import json
import re
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = "./chroma_db"
TENANT_DIRS = {
    "tenant_a": f"{BASE_DIR}/tenant_a",
    "tenant_b": f"{BASE_DIR}/tenant_b",
}

PLACEHOLDER_MAP = {
    "{{Website URL}}": "website_url",
    "{{Customer Support Phone Number}}": "support_phone",
    "{{Customer Support Email}}": "support_email",
    "{{Live Chat URL}}": "live_chat_url",
    "{{Customer Support Hours}}": "support_hours",
}

# If these appear in the retrieved reply, we ask for digits
ASK_IF_MISSING = [
    "{{Order Number}}",
    "{{Tracking Number}}",
]

MAX_DISTANCE = 1.0

DIGITS_ONLY = re.compile(r"^\d+$")

def load_tenants():
    with open("tenants.json", "r", encoding="utf-8") as f:
        return json.load(f)

def fill_placeholders(text: str, tenant_cfg: dict) -> str:
    for ph, key in PLACEHOLDER_MAP.items():
        if ph in text:
            val = tenant_cfg.get(key)
            if val:
                text = text.replace(ph, val)
    return text

def find_missing_required(text: str) -> list[str]:
    return [ph for ph in ASK_IF_MISSING if ph in text]

def ask_for_id_question(missing: list[str]) -> str:
    # digits only
    if "{{Order Number}}" in missing and "{{Tracking Number}}" in missing:
        return "Please send your order number or tracking number (digits only)."
    if "{{Order Number}}" in missing:
        return "Please send your order number (digits only)."
    if "{{Tracking Number}}" in missing:
        return "Please send your tracking number (digits only)."
    return "Please send the relevant ID (digits only)."

def channel_shorten(text: str, channel: str) -> str:
    # light formatting: collapse extra blank lines for chat channels
    if channel in {"whatsapp", "web_chat"}:
        text = re.sub(r"\n{2,}", "\n", text).strip()
    return text

def main():
    tenants = load_tenants()

    tenant = input("Choose tenant (tenant_a / tenant_b): ").strip()
    if tenant not in TENANT_DIRS:
        raise ValueError("Invalid tenant. Use: tenant_a or tenant_b")
    if tenant not in tenants:
        raise ValueError(f"Missing tenant config for {tenant} in tenants.json")

    tenant_cfg = tenants[tenant]

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = Chroma(persist_directory=TENANT_DIRS[tenant], embedding_function=embeddings)

    print(f"\nSupport Bot ({tenant}) — type 'exit' to quit\n")

    pending_id_type = None  # None | "order_or_tracking" | "order" | "tracking"
    last_channel = "web_chat"  # default; updated after retrieval

    while True:
        user_text = input("User> ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        # SLOT-FILLING: if we asked for an ID and user sends digits, treat it as the missing ID
        if pending_id_type is not None:
            if DIGITS_ONLY.match(user_text):
                provided_id = user_text
                # Build a better retrieval query that preserves the topic
                # (We don't have a real order backend, so we retrieve a good template response)
                if pending_id_type == "order":
                    query = f"track order {provided_id}"
                elif pending_id_type == "tracking":
                    query = f"track delivery {provided_id}"
                else:
                    query = f"track order delivery {provided_id}"

                pending_id_type = None  # clear pending state

                results = vs.similarity_search_with_score(query, k=1)
                if not results:
                    print("\nBot> Thanks. I couldn’t find a matching help article. Please contact support.\n")
                    continue

                doc, distance = results[0]
                reply = (doc.metadata.get("support_reply") or "").strip()
                channel = doc.metadata.get("channel") or last_channel
                last_channel = channel

                reply = fill_placeholders(reply, tenant_cfg)
                reply = channel_shorten(reply, channel)

                # If the template still contains placeholders, just acknowledge the ID
                if "{{Order Number}}" in reply or "{{Tracking Number}}" in reply:
                    reply = f"Thanks. I received your ID: {provided_id}. In a real system, I’d now look up the live status and share the ETA."

                print(f"\nBot> {reply}\n")
                continue
            else:
                # user didn't send digits; remind and stay in pending mode
                print("\nBot> Please send digits only (e.g., 874567).\n")
                continue

        # NORMAL MODE: retrieve by user text
        results = vs.similarity_search_with_score(user_text, k=1)
        if not results:
            print("\nBot> I couldn’t find anything relevant. Ask about orders, delivery, refunds, payment, or account.\n")
            continue

        doc, distance = results[0]
        if distance is not None and distance > MAX_DISTANCE:
            print("\nBot> I’m not sure I can help with that. Ask a customer-support question (order, delivery, refund, payment, account).\n")
            print(f"   (distance={distance:.3f}, threshold={MAX_DISTANCE})\n")
            continue

        reply = (doc.metadata.get("support_reply") or "").strip()
        channel = doc.metadata.get("channel") or "web_chat"
        last_channel = channel

        reply = fill_placeholders(reply, tenant_cfg)

        missing = find_missing_required(reply)
        if missing:
            # Set pending state based on what's missing
            if "{{Order Number}}" in missing and "{{Tracking Number}}" in missing:
                pending_id_type = "order_or_tracking"
            elif "{{Order Number}}" in missing:
                pending_id_type = "order"
            elif "{{Tracking Number}}" in missing:
                pending_id_type = "tracking"
            reply = ask_for_id_question(missing)

        reply = channel_shorten(reply, channel)

        intent = doc.metadata.get("intent")
        category = doc.metadata.get("category")

        print(f"\nBot> {reply}")
        print(f"   (tenant={tenant}, channel={channel}, intent={intent}, category={category}, distance={distance:.3f})\n")

if __name__ == "__main__":
    main()
