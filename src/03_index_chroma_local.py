import os
import json
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

IN_PATH = "./data/bitext_documents.jsonl"
BASE_DIR = "./chroma_db"

TENANT_DIRS = {
    "tenant_a": os.path.join(BASE_DIR, "tenant_a"),
    "tenant_b": os.path.join(BASE_DIR, "tenant_b"),
}

# Load docs and split by tenant
tenant_docs = {"tenant_a": [], "tenant_b": []}

with open(IN_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        md = obj["metadata"]
        t = md["tenant_id"]
        tenant_docs[t].append(Document(page_content=obj["page_content"], metadata=md))

print("Loaded docs:", {k: len(v) for k, v in tenant_docs.items()})

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Build a separate vector DB per tenant (strong isolation)
for tenant_id, docs in tenant_docs.items():
    persist_dir = TENANT_DIRS[tenant_id]

    # fresh build each time (optional but keeps it clean)
    os.makedirs(persist_dir, exist_ok=True)

    vs = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
    )

    print(f"✅ Indexed {len(docs)} docs for {tenant_id} -> {persist_dir}")
