import re
import spacy

nlp = spacy.load("en_core_web_sm")

def clean_text(text):

    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    return text


def extract_email(text):

    emails = re.findall(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )

    return emails[0] if emails else None


def extract_phone(text):

    phones = re.findall(
        r"\+?\d[\d\s\-]{8,}\d",
        text
    )

    return phones[0] if phones else None


def extract_entities(text):

    doc = nlp(text)

    persons = []
    organizations = []
    locations = []

    for ent in doc.ents:

        if ent.label_ == "PERSON":
            persons.append(ent.text)

        if ent.label_ == "ORG":
            organizations.append(ent.text)

        if ent.label_ == "GPE":
            locations.append(ent.text)

    return persons, organizations, locations