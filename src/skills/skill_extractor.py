import pandas as pd

# Load skills dataset
skills_df = pd.read_csv("data/knowledge_base/onet_skills.csv")

print("Skill columns detected:", skills_df.columns)

# Build a skill list from available columns
skill_list = []

if "label_cleaned" in skills_df.columns:
    skill_list.extend(skills_df["label_cleaned"].dropna().str.lower().tolist())

if "altLabels" in skills_df.columns:
    for item in skills_df["altLabels"].dropna():
        synonyms = str(item).lower().split(";")
        skill_list.extend([s.strip() for s in synonyms])

# Remove duplicates
skill_list = list(set(skill_list))

print("Total skills loaded:", len(skill_list))


def detect_skills(text):

    text = text.lower()

    detected = []

    for skill in skill_list:
        if skill in text:
            detected.append(skill)

    return list(set(detected))