import json
from pathlib import Path

import fitz  # PyMuPDF

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = (
    PROJECT_ROOT / "data" / "raw" / "sources" / "vehicle_and_traffic_management.pdf"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "selected_rules"

RAW_TEXT_DIR = OUTPUT_DIR / "raw_text"
IMAGE_DIR = OUTPUT_DIR / "page_images"

COMBINED_TEXT_PATH = OUTPUT_DIR / "selected_rules_raw.txt"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"


# --------------------------------------------------
# SELECTED PDF PAGES
#
# Page numbers below are 1-based PDF page numbers,
# not necessarily the printed page numbers.
# --------------------------------------------------

SELECTED_SECTIONS = {
    "driving_licence": {
        "description": "Chapter 4 - Driving licence provisions",
        "pages": range(15, 19),
    },
    "driver_conductor_duties": {
        "description": "Rule 58 - Driver and conductor duties",
        "pages": range(36, 38),
    },
    "traffic_signals": {
        "description": "Rule 60 - Traffic signals",
        "pages": range(38, 39),
    },
    "traffic_signs_schedule_63": {
        "description": "Schedule 63 - Traffic signs",
        "pages": range(184, 207),
    },
}


# --------------------------------------------------
# EXTRACTION
# --------------------------------------------------


def extract_selected_pages():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Source PDF not found: {PDF_PATH}")

    RAW_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    pdf = fitz.open(PDF_PATH)

    combined_text = []
    manifest = []

    total_pages = len(pdf)

    for section_name, section_info in SELECTED_SECTIONS.items():

        print(f"\nProcessing: {section_name}")

        section_dir = RAW_TEXT_DIR / section_name
        section_dir.mkdir(parents=True, exist_ok=True)

        for page_number in section_info["pages"]:

            if page_number < 1 or page_number > total_pages:
                print(f"Skipping invalid page: {page_number}")
                continue

            # PyMuPDF uses zero-based page indexing.
            page = pdf[page_number - 1]

            # Extract original PDF text without corrections.
            extracted_text = page.get_text("text")

            # Save individual page text.
            text_filename = f"page_{page_number:03}.txt"
            text_path = section_dir / text_filename

            text_path.write_text(
                extracted_text,
                encoding="utf-8",
            )

            # Render original page for visual verification.
            image_filename = f"page_{page_number:03}.png"
            image_path = IMAGE_DIR / image_filename

            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False,
            )

            pixmap.save(str(image_path))

            # Record extraction metadata.
            page_data = {
                "section": section_name,
                "description": section_info["description"],
                "pdf_page_number": page_number,
                "text_file": str(text_path.relative_to(PROJECT_ROOT)),
                "image_file": str(image_path.relative_to(PROJECT_ROOT)),
                "character_count": len(extracted_text),
                "has_extractable_text": bool(extracted_text.strip()),
            }

            manifest.append(page_data)

            combined_text.append(
                f"\n\n{'=' * 70}\n"
                f"SECTION: {section_name}\n"
                f"PDF PAGE: {page_number}\n"
                f"{'=' * 70}\n\n"
                f"{extracted_text}"
            )

            print(f"  Page {page_number}: " f"{len(extracted_text)} characters")

    pdf.close()

    # Save combined extraction.
    COMBINED_TEXT_PATH.write_text(
        "".join(combined_text),
        encoding="utf-8",
    )

    # Save manifest.
    MANIFEST_PATH.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETED")
    print("=" * 60)

    print(f"Total PDF pages: {total_pages}")
    print(f"Selected pages: {len(manifest)}")
    print(f"Combined text: {COMBINED_TEXT_PATH}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Page images: {IMAGE_DIR}")


if __name__ == "__main__":
    extract_selected_pages()
