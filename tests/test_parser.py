from parsers.pdf_parser import extract_text_from_docx

file_path = "data/raw_resumes/Shashank.docx"

text = extract_text_from_docx(file_path)

print("\n------ Extracted Text Preview ------\n")
print(text[:1000])