import pdfplumber
from pathlib import Path

import pytesseract
from pytesseract import TesseractNotFoundError
from loguru import logger


class PDFLoader:

    def load(self, pdf_path: str) -> str:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        try:
            pytesseract.get_tesseract_version()
            ocr_available = True
        except TesseractNotFoundError:
            ocr_available = False
            logger.warning(
                "Tesseract OCR is not installed or not on PATH. "
                "Scanned PDFs will not be processed."
            )

        text = ""

        with pdfplumber.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"
                    continue

                if not ocr_available:
                    logger.debug(
                        f"Skipping OCR on page {page_number} because Tesseract is unavailable."
                    )
                    continue

                logger.debug(
                    f"No text extracted from page {page_number}; attempting OCR fallback."
                )

                try:
                    page_image = page.to_image(resolution=300).original
                    ocr_text = pytesseract.image_to_string(page_image)
                    if ocr_text:
                        text += ocr_text + "\n"
                except Exception as exc:
                    logger.warning(
                        f"OCR fallback failed for page {page_number}: {exc}"
                    )

        cleaned_text = text.strip()
        if not cleaned_text and not ocr_available:
            raise RuntimeError(
                "PDF text could not be extracted and Tesseract OCR is not installed. "
                "Install Tesseract or provide a text-based PDF document."
            )

        return cleaned_text