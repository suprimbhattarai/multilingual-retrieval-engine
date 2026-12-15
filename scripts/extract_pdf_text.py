from pathlib import Path
from pypdf import PdfReader

PDF_PATH = Path("data/raw/sources/vehicle_and_traffic_management.pdf")

OUTPUT_PATH = Path("data/processed/vehicle_and_traffic_management.txt")


def extract_pdf(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        page_content = (
            f"\n\n{'=' * 70}\n" f"PAGE: {page_number}\n" f"{'=' * 70}\n\n" f"{text}"
        )

        extracted_pages.append(page_content)

    return "\n".join(extracted_pages)


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    extracted_text = extract_pdf(PDF_PATH)

    OUTPUT_PATH.write_text(extracted_text, encoding="utf-8")

    print("PDF extraction completed.")
    print(f"Output file: {OUTPUT_PATH}")
    print(f"Characters extracted: {len(extracted_text)}")


if __name__ == "__main__":
    main()
