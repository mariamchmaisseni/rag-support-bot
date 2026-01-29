from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

PERSIST_DIR = "./chroma_db/bitext_local"

# Use the SAME embedding model you indexed with
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
retriever = vs.as_retriever(search_kwargs={"k": 4})

q = input("\nQuery> ").strip()
docs = retriever.invoke(q)

print("\nTop matches:")
for i, d in enumerate(docs, 1):
    print(f"\n--- Result {i} ---")
    print(d.page_content[:700])
    print("meta:", d.metadata)
