import io
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from BACKEND import app as backend


def pdf_bytes(*pages):
    buffer = io.BytesIO()
    doc = canvas.Canvas(buffer)
    for text in pages:
        if text:
            doc.drawString(72, 720, text)
        doc.showPage()
    doc.save()
    return buffer.getvalue()


class DocumentChatTest(unittest.TestCase):
    def setUp(self):
        with backend._document_lock:
            backend._documents.clear()
        mode = patch.dict(os.environ, {"DOCCHAT_RETRIEVER": "lexical"})
        mode.start()
        self.addCleanup(mode.stop)
        self.client = TestClient(backend.app)
        self.addCleanup(self.client.close)

    def index(self, *pages):
        response = self.client.post("/index_pdf", files={"file": ("lecture.pdf", pdf_bytes(*pages), "application/pdf")})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["document_id"]

    def ask(self, doc_id, question):
        return self.client.post("/ask", json={"document_id": doc_id, "question": question})

    def test_same_named_documents_are_isolated_and_answers_cite_correct_page(self):
        first = self.index("A general introduction.", "The glacier survey used a radar telescope.")
        second = self.index("The music recitals start in September.")
        self.assertNotEqual(first, second)
        report = self.ask(first, "What did the glacier survey use?").json()
        self.assertEqual(report["status"], "evidence_found")
        self.assertEqual(report["sources"][0]["page"], 2)
        self.assertIn("radar telescope", report["answer"])
        self.assertEqual(self.ask(first, "When do music recitals start?").json()["status"], "insufficient_evidence")
        self.assertEqual(self.ask(second, "What did the glacier survey use?").json()["status"], "insufficient_evidence")

    def test_single_passage_no_duplicate_results(self):
        doc_id = self.index("The library closes at six in the evening.")
        answer = self.ask(doc_id, "When does the library close?").json()
        self.assertEqual(len(answer["sources"]), 1)
        self.assertEqual(answer["sources"][0]["page"], 1)

    def test_image_only_equivalent_empty_pdf_reports_no_selectable_text(self):
        response = self.client.post("/index_pdf", files={"file": ("blank.pdf", pdf_bytes(""), "application/pdf")})
        self.assertEqual(response.status_code, 422)
        self.assertIn("OCR", response.json()["detail"])

    def test_invalid_input_and_unknown_document(self):
        response = self.client.post("/index_pdf", files={"file": ("wrong.pdf", b"not a PDF", "application/pdf")})
        self.assertEqual(response.status_code, 415)
        self.assertEqual(self.ask("0" * 32, "Where is the library?").status_code, 404)
        self.assertEqual(self.ask("0" * 32, "  ").status_code, 422)

    def test_size_limit_and_invalid_pdf_return_clear_errors(self):
        with patch.object(backend, "MAX_UPLOAD", 4):
            response = self.client.post("/index_pdf", files={"file": ("large.pdf", pdf_bytes("Valid text"), "application/pdf")})
        self.assertEqual(response.status_code, 413)
        broken = self.client.post("/index_pdf", files={"file": ("broken.pdf", b"%PDF-1.7\n", "application/pdf")})
        self.assertEqual(broken.status_code, 422)

    def test_document_cache_is_bounded(self):
        with patch.object(backend, "MAX_DOCUMENTS", 2):
            old = self.index("First document.")
            self.index("Second document.")
            self.index("Third document.")
        self.assertEqual(self.ask(old, "First document?").status_code, 404)


if __name__ == "__main__":
    unittest.main()
