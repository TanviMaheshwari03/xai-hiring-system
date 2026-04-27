import pandas as pd
from src.embeddings.embedding_model import get_embedding

jobs = pd.read_csv("data/jobs/jobs_cleaned.csv")

# 🔥 Fix: remove NaN and ensure text
jobs["clean_description"] = jobs["clean_description"].fillna("").astype(str)

# Optional: remove empty rows
jobs = jobs[jobs["clean_description"].str.strip() != ""]

print("Generating embeddings...")

jobs["embedding"] = jobs["clean_description"].apply(get_embedding)

jobs.to_csv("data/jobs/jobs_embeddings.csv", index=False)

print("Job embeddings created:", len(jobs))