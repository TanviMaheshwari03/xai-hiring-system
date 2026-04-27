import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import ast
import re

# ---------- SAFE PARSER ----------
def parse_embedding(x):
    try:
        if isinstance(x, str) and "," in x:
            return np.array(ast.literal_eval(x))
        elif isinstance(x, str):
            vec = np.fromstring(x.strip("[]"), sep=" ")
            if len(vec) > 0:
                return vec
    except:
        pass
    return None


# ---------- LOAD DATA ----------
resumes = pd.read_csv("data/dataset/resume_ai_dataset_large.csv")
jobs = pd.read_csv("data/jobs/jobs_embeddings.csv")

print("Initial resumes:", len(resumes))
print("Initial jobs:", len(jobs))

print("\nResume columns:", resumes.columns)
print("Job columns:", jobs.columns)


# ---------- PARSE EMBEDDINGS ----------
resumes["embedding"] = resumes["embedding"].apply(parse_embedding)
jobs["embedding"] = jobs["embedding"].apply(parse_embedding)

resumes = resumes.dropna(subset=["embedding"])
jobs = jobs.dropna(subset=["embedding"])

print("\nAfter cleaning resumes:", len(resumes))
print("After cleaning jobs:", len(jobs))


# ---------- SAFETY CHECK ----------
if len(resumes) == 0 or len(jobs) == 0:
    print("❌ ERROR: No valid embeddings found.")
    exit()


# ---------- DETECT TEXT COLUMNS ----------
resume_text_col = None
job_text_col = None

# Try to auto-detect resume text column
for col in resumes.columns:
    if "text" in col.lower():
        resume_text_col = col
        break

# Try to auto-detect job text column
for col in jobs.columns:
    if "description" in col.lower() or "text" in col.lower():
        job_text_col = col
        break

print("\nUsing resume text column:", resume_text_col)
print("Using job text column:", job_text_col)


# ---------- DEBUG SHAPES ----------
print("\nSample resume embedding shape:", resumes.iloc[0]["embedding"].shape)
print("Sample job embedding shape:", jobs.iloc[0]["embedding"].shape)


# ---------- SAMPLING ----------
sample_size = min(300, len(resumes))
job_sample_size = min(50, len(jobs))

resumes_sample = resumes.sample(sample_size, random_state=42)
jobs_sample = jobs.sample(job_sample_size, random_state=42)


# ---------- BUILD TRAINING DATA ----------
training_data = []
debug_count = 0
pair_count = 0

for _, r in resumes_sample.iterrows():
    r_vec = np.array(r["embedding"]).reshape(1, -1)

    for _, j in jobs_sample.iterrows():
        j_vec = np.array(j["embedding"]).reshape(1, -1)

        if r_vec.shape != j_vec.shape:
            continue

        pair_count += 1

        score = cosine_similarity(r_vec, j_vec)[0][0]

        if debug_count < 5:
            print("Sample score:", score)
            debug_count += 1

        # ---------- LABEL ----------
        label = 1 if score > 0.5 else 0

        # ---------- FEATURE ENGINEERING ----------
        resume_text = str(r.get("skills", "")) + " " + str(r.get("organizations", ""))
        job_text = str(j.get("combined_text", ""))

        resume_len = len(resume_text)
        job_len = len(job_text)

        resume_words = set(re.findall(r'\b\w+\b', resume_text.lower()))
        job_words = set(re.findall(r'\b\w+\b', job_text.lower()))

        word_overlap = len(resume_words.intersection(job_words))

        length_ratio = resume_len / (job_len + 1)

        # ---------- APPEND ----------
        training_data.append({
            "resume_id": r.get("file", "unknown"),
            "job_id": j.get("job_id", str(j.name)),

            "similarity_score": score,  # remove later in training

            "resume_length": resume_len,
            "job_length": job_len,
            "word_overlap": word_overlap,
            "length_ratio": length_ratio,
            "overlap_ratio": word_overlap / (len(job_words) + 1),

            "label": label
        })


# ---------- SUMMARY ----------
print("\nTotal pairs evaluated:", pair_count)

df = pd.DataFrame(training_data)

# ---------- SAVE ----------
if len(df) == 0:
    print("❌ ERROR: No training data generated")
else:
    df.to_csv("data/dataset/training_data.csv", index=False)
    print("✅ Training data created:", len(df))