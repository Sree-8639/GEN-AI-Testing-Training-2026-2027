import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document as DocxDocument
from openpyxl import Workbook
from pptx import Presentation

from app.multimodal import (
    extract_text_from_bytes,
    sanitize_filename,
    save_uploaded_to_knowledge_base,
)


class MultimodalExtractionTests(unittest.TestCase):
    def test_sanitize_filename_removes_unsafe_characters(self) -> None:
        self.assertEqual(sanitize_filename("../../my file (2026).pdf"), "my_file_2026.pdf")

    def test_extract_docx_paragraphs_and_tables(self) -> None:
        doc = DocxDocument()
        doc.add_paragraph("SVEC Placement Notice 2026")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Company"
        table.cell(0, 1).text = "Package"
        table.cell(1, 0).text = "TCS"
        table.cell(1, 1).text = "7 LPA"
        buf = io.BytesIO()
        doc.save(buf)

        text, kind = extract_text_from_bytes(buf.getvalue(), "notice.docx")
        self.assertEqual(kind, "DOCX")
        self.assertIn("SVEC Placement Notice 2026", text)
        self.assertIn("TCS\t7 LPA", text)

    def test_extract_excel_multiple_sheets(self) -> None:
        wb = Workbook()
        ws = wb.active
        ws.title = "Fees"
        ws.append(["Branch", "Fee"])
        ws.append(["CSE", 77200])
        buf = io.BytesIO()
        wb.save(buf)

        text, kind = extract_text_from_bytes(buf.getvalue(), "fees.xlsx")
        self.assertEqual(kind, "Excel")
        self.assertIn("[Sheet: Fees]", text)
        self.assertIn("CSE\t77200", text)

    def test_extract_pptx_slide_text(self) -> None:
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = "Silver Jubilee"
        slide.placeholders[1].text = "25 Years of SVEC"
        buf = io.BytesIO()
        prs.save(buf)

        text, kind = extract_text_from_bytes(buf.getvalue(), "deck.pptx")
        self.assertEqual(kind, "PPTX")
        self.assertIn("[Slide 1]", text)
        self.assertIn("Silver Jubilee", text)
        self.assertIn("25 Years of SVEC", text)

    def test_extract_csv_and_json(self) -> None:
        csv_text, csv_kind = extract_text_from_bytes(b"Dept,Intake\nCSE,300\n", "seats.csv")
        self.assertEqual(csv_kind, "CSV")
        self.assertIn("CSE\t300", csv_text)

        payload = json.dumps({"college": "SVEC", "year": 2001}).encode("utf-8")
        json_text, json_kind = extract_text_from_bytes(payload, "info.json")
        self.assertEqual(json_kind, "JSON")
        self.assertIn('"college": "SVEC"', json_text)

    def test_extract_pdf_bytes(self) -> None:
        # Minimal valid 1-page PDF generated in pure bytes with literal text
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
            b"4 0 obj << /Length 48 >> stream\n"
            b"BT /F1 12 Tf 20 100 Td (Hello SVEC PDF) Tj ET\n"
            b"endstream endobj\n"
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
            b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n"
            b"0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n"
            b"0000000338 00000 n \ntrailer << /Size 6 /Root 1 0 R >>\nstartxref\n408\n%%EOF"
        )
        text, kind = extract_text_from_bytes(pdf_bytes, "hello.pdf")
        self.assertEqual(kind, "PDF")
        self.assertIn("Hello SVEC PDF", text)

    @patch("app.multimodal.transcribe_audio_bytes", return_value="Welcome to SVEC campus tour.")
    def test_audio_uses_whisper_transcriber(self, mock_transcribe) -> None:
        text, kind = extract_text_from_bytes(b"fake-mp3-bytes", "tour.mp3")
        self.assertEqual(kind, "Audio Transcript")
        self.assertEqual(text, "Welcome to SVEC campus tour.")
        mock_transcribe.assert_called_once()

    def test_unsupported_extension_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported file type"):
            extract_text_from_bytes(b"abc", "archive.zip")

    def test_save_uploaded_to_knowledge_base_creates_txt(self) -> None:
        wb = Workbook()
        ws = wb.active
        ws.append(["Hostel", "Fee"])
        ws.append(["Boys Hostel", 85000])
        buf = io.BytesIO()
        wb.save(buf)

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_path, text, kind = save_uploaded_to_knowledge_base(
                buf.getvalue(), "hostel_fees.xlsx", data_dir=tmp_dir
            )
            self.assertTrue(saved_path.exists())
            self.assertEqual(saved_path.name, "hostel_fees_xlsx.txt")
            self.assertEqual(kind, "Excel")
            self.assertIn("Boys Hostel\t85000", text)


if __name__ == "__main__":
    unittest.main()
