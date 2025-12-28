# Code for preprocessing text and image

import re
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

#Text normalization: lowercase, upper case
def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

#PDF conversion of images and OCR (Tesseract butt)
def preprocess_pdf(pdf_path):
    images = convert_from_path(pdf_path, dpi=300)
    texts = []
    for img in images:
        text = pytesseract.image_to_string(img, lang='ukr+eng')
        texts.append(normalize_text(text))
    return texts

# Using example
if __name__ == "__main__":
    texts = preprocess_pdf("path/to/pdf.pdf")
    print(texts[0][:100])  # First 100 characters of the first page