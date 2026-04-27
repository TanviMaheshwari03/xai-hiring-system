import pandas as pd
import numpy as np
import ast
from sklearn.metrics.pairwise import cosine_similarity

resumes = pd.read_csv("data/dataset/resume_ai_dataset.csv")

jobs = pd.read_csv("data/jobs/jobs_embeddings.csv")

resumes["embedding"] = resumes["embedding"].apply(ast.literal_eval)

jobs["embedding"] = jobs["embedding"].apply(ast.literal_eval)

results = []

for _, r in resumes.iterrows():

    r_emb = np.array(r["embedding"]).reshape(1, -1)

    for _, j in jobs.iterrows():

        j_emb = np.array(j["embedding"]).reshape(1, -1)

        score = cosine_similarity(r_emb, j_emb)[0][0]

        results.append({
            "resume": r["file"],
            "job": j["clean_description"][:50],
            "score": score
        })


df = pd.DataFrame(results)

df = df.sort_values("score", ascending=False)

df.to_csv("data/dataset/job_matches.csv", index=False)

print("Matching complete")