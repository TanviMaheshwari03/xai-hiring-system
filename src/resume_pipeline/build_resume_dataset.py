import os
import pandas as pd
from tqdm import tqdm

from src.parsers.file_parser import extract_text
from src.parsers.resume_parser import clean_text, extract_email, extract_phone, extract_entities
from src.skills.skill_extractor import detect_skills
from src.embeddings.embedding_model import get_embedding

# 📂 Input folder (raw resumes)
resume_folder = "data/large_resumes"

# 📂 Output folder (processed dataset)
output_path = "data/dataset/resume_ai_dataset_large.csv"

records = []

# ✅ STEP 1: Filter only .txt files + limit for testing
files = [f for f in os.listdir(resume_folder) if f.endswith(".txt")][:500]

print(f"Processing {len(files)} resumes...\n")

for file in tqdm(files):

    path = os.path.join(resume_folder, file)

    try:
        # 📄 Extract text
        text = extract_text(path)

        # ❌ Skip empty / bad resumes
        if not text or len(text.strip()) < 50:
            continue

        # 🧹 Clean text
        text = clean_text(text)

        # 📧 Extract info
        email = extract_email(text)
        phone = extract_phone(text)

        # 🧠 NLP Entities
        persons, orgs, locs = extract_entities(text)

        # 🛠 Skills
        skills = detect_skills(text)

        # 🔥 Embedding (AI core)
        embedding = get_embedding(text)

        # 📦 Store record
        records.append({
            "file": file,
            "name": ",".join(persons),
            "email": email,
            "phone": phone,
            "skills": ",".join(skills),
            "organizations": ",".join(orgs),
            "location": ",".join(locs),
            "text_length": len(text),
            "embedding": embedding.tolist()
        })

    except Exception as e:
        print(f"❌ Error processing {file}: {e}")

# 📊 Convert to DataFrame
df = pd.DataFrame(records)

# 📁 Ensure output folder exists
os.makedirs("data/dataset", exist_ok=True)

# 💾 Save dataset
df.to_csv(output_path, index=False)

print("\n✅ Resume dataset created:", len(df))
print("📁 Saved at:", output_path)