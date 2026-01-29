import os
import json
from datasets import load_from_disk

DATA_DIR = "./data/bitext_customer_support"
OUT_PATH = "./data/bitext_documents.jsonl"

CHANNELS = ["web_chat", "whatsapp", "email"]  # omnichannel-ready

ds = load_from_disk(DATA_DIR)
train = ds["train"]

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

with open(OUT_PATH, "w", encoding="utf-8") as f:
    for i, row in enumerate(train):
        tenant_id = "tenant_a" if (i % 2 == 0) else "tenant_b"
        channel = CHANNELS[i % len(CHANNELS)]

        f.write(
            json.dumps(
                {
                    "id": i,
                    "page_content": row["instruction"],
                    "metadata": {
                        "tenant_id": tenant_id,
                        "channel": channel,
                        "support_reply": row["response"],
                        "intent": row.get("intent"),
                        "category": row.get("category"),
                        "flags": row.get("flags"),
                        "source": "bitext_customer_support",
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
        )

print("✅ Wrote:", OUT_PATH)
print("✅ Rows:", len(train))
print("✅ Tenants: tenant_a (even ids), tenant_b (odd ids)")
