import os
from datasets import load_dataset

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# Keep HF cache inside the project (optional but tidy)
os.environ["HF_HOME"] = os.path.abspath("./hf_cache")

# 1) Download + load into memory
ds = load_dataset(DATASET_NAME)

# 2) Save locally (so you don't re-download every run)
out_dir = "./data/bitext_customer_support"
ds.save_to_disk(out_dir)

print("✅ Saved to:", out_dir)
print("✅ Split keys:", list(ds.keys()))
print("✅ Columns:", ds["train"].column_names)
print("✅ Rows (train):", len(ds["train"]))
