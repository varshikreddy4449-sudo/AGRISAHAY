"""
PDF File Processing & Text Extraction
"""
from pypdf import PdfReader


def extract_pdf_text(pdf_file):
    """Extract text from uploaded PDF file"""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text


def chunk_text(text, chunk_size=400):
    """Split text into chunks of specified word count"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks
