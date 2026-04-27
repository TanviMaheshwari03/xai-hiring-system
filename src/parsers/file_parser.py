import pdfplumber
import docx

def extract_text(file_path):

    # PDF
    if file_path.lower().endswith(".pdf"):

        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                content = page.extract_text()
                if content:
                    text += content + "\n"
        return text

    # DOCX
    elif file_path.lower().endswith(".docx"):

        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])

    # TXT (NEW)
    elif file_path.lower().endswith(".txt"):

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    return ""