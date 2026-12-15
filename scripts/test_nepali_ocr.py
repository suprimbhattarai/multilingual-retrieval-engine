from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

OUTPUT_DIR = Path("data/processed/ocr_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Test representative pages, using zero-based indexes.
PAGES = [0, 1, 9, 199]

pdf = pymupdf.open(PDF_PATH)

for page_index in PAGES:
    page = pdf[page_index]

    # Render at 300 DPI for OCR.
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(300 / 72, 300 / 72),
        alpha=False,
    )

    image_path = OUTPUT_DIR / f"page_{page_index + 1}.png"
    pix.save(image_path)

    image = Image.open(image_path)

    text = pytesseract.image_to_string(
        image,
        lang="ne+eng",
        config="--psm 6",
    )

    output_path = OUTPUT_DIR / f"page_{page_index + 1}.txt"
    output_path.write_text(text, encoding="utf-8")

    print(f"\n{'=' * 60}")
    print(f"PAGE {page_index + 1}")
    print("=" * 60)
    print(text[:1500])
