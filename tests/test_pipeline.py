import pytest

from ai_legal_assistant.ingestion.pdf_loader import PDFLoader
from ai_legal_assistant.pipeline import LegalAssistantPipeline


def test_package_importable():
    assert PDFLoader is not None
    assert LegalAssistantPipeline is not None


def test_pdf_loader_missing_file_raises():
    loader = PDFLoader()
    with pytest.raises(FileNotFoundError):
        loader.load("does_not_exist_12345.pdf")
