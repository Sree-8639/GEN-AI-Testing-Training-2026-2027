import tempfile
import unittest
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document

from app.ingestion import load_documents
from app.multimodal import describe_ocr_status, extract_text_from_pdf_bytes
from app.rag import reciprocal_rank_fusion
from app.scheduler import get_sync_status, start_periodic_website_sync, stop_periodic_website_sync
from app.voice import clean_text_for_speech, detect_language, translate_telugu_query_hints
from app.web_search import _extract_clean_text_and_links, _is_allowed_url
from evals.run_eval import score_answer


class AdvancedFeaturesTests(unittest.TestCase):
    def test_load_documents_ingests_pdf_docx_csv_and_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            (data_dir / "a_notes.txt").write_text("SVEC overview text.", encoding="utf-8")
            (data_dir / "b_seats.csv").write_text("Branch,Intake\nCSE,300\n", encoding="utf-8")
            doc = DocxDocument()
            doc.add_paragraph("SVEC circular content.")
            doc.save(data_dir / "c_circular.docx")
            pdf_bytes = (
                b"%PDF-1.4\n"
                b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
                b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
                b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
                b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
                b"4 0 obj << /Length 47 >> stream\n"
                b"BT /F1 12 Tf 20 100 Td (SVEC PDF Notice) Tj ET\n"
                b"endstream endobj\n"
                b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
                b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n"
                b"0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n"
                b"0000000337 00000 n \ntrailer << /Size 6 /Root 1 0 R >>\nstartxref\n407\n%%EOF"
            )
            (data_dir / "d_notice.pdf").write_bytes(pdf_bytes)

            docs = load_documents(data_dir)

        self.assertEqual(
            [d.metadata["source"] for d in docs],
            ["a_notes.txt", "b_seats.csv", "c_circular.docx", "d_notice.pdf"],
        )
        self.assertIn("CSE\t300", docs[1].page_content)
        self.assertIn("SVEC circular content.", docs[2].page_content)
        self.assertIn("SVEC PDF Notice", docs[3].page_content)

    def test_reciprocal_rank_fusion_promotes_consensus_document(self) -> None:
        d1 = Document(page_content="doc1", metadata={"source": "s"})
        d2 = Document(page_content="doc2", metadata={"source": "s"})
        d3 = Document(page_content="doc3", metadata={"source": "s"})

        list_a = [("id1", d1, 0.9), ("id2", d2, 0.8)]
        list_b = [("id2", d2, 0.95), ("id3", d3, 0.7)]
        fused = reciprocal_rank_fusion([list_a, list_b], k0=60)

        self.assertEqual(fused[0][0].page_content, "doc2")
        self.assertGreater(fused[0][1], fused[1][1])

    def test_telugu_detection_hints_and_tts_cleaning(self) -> None:
        self.assertEqual(detect_language("బీటెక్ ఫీజు ఎంత?"), "te")
        self.assertEqual(detect_language("What is B.Tech fee?"), "en")
        hints = translate_telugu_query_hints("సీఎస్ఈ ఫీజు ఎంత?")
        self.assertIn("fee", hints)
        self.assertIn("cse", hints)
        cleaned = clean_text_for_speech("**Hello** [SVEC](https://srivasaviengg.ac.in) | `77,200`")
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("SVEC", cleaned)

    def test_website_allowlist_and_html_extraction(self) -> None:
        self.assertTrue(_is_allowed_url("https://srivasaviengg.ac.in/admissions", "https://srivasaviengg.ac.in"))
        self.assertTrue(_is_allowed_url("https://alumni.srivasaviengg.ac.in/", "https://srivasaviengg.ac.in"))
        self.assertFalse(_is_allowed_url("http://127.0.0.1:8080/admin", "https://srivasaviengg.ac.in"))
        self.assertFalse(_is_allowed_url("https://evil.example.com", "https://srivasaviengg.ac.in"))

        html = """
        <html><head><title>SVEC Test</title><style>body{color:red}</style></head>
        <body><script>alert(1)</script><h1>Welcome SVEC</h1>
        <a href="/admissions">Admissions</a>
        <a href="https://evil.example.com">Bad</a></body></html>
        """
        title, text, links = _extract_clean_text_and_links(html, "https://srivasaviengg.ac.in", "https://srivasaviengg.ac.in")
        self.assertEqual(title, "SVEC Test")
        self.assertIn("Welcome SVEC", text)
        self.assertNotIn("alert(1)", text)
        self.assertEqual(links, ["https://srivasaviengg.ac.in/admissions"])

    def test_eval_scorer_exact_and_refusal(self) -> None:
        passed, recall, missing = score_answer(
            {"required_facts": ["1,260", "300"], "alt_facts": ["1260"]},
            "Total B.Tech intake is 1,260 seats with 300 in CSE.",
        )
        self.assertTrue(passed)
        self.assertEqual(recall, 1.0)
        self.assertEqual(missing, [])

        refused, r_recall, _ = score_answer(
            {"expect_refusal": True},
            "The knowledge base does not specify hostel mess fees.",
        )
        self.assertTrue(refused)
        self.assertEqual(r_recall, 1.0)

        te_refused, _, _ = score_answer(
            {"expect_refusal": True},
            "అందుబాటులో ఉన్న సమాచారంలో హాస్టల్ మెస్ ఫీజు వివరాలు పేర్కొనబడలేదు.",
        )
        self.assertTrue(te_refused)

    def test_ocr_status_and_scheduler_lifecycle(self) -> None:
        status = describe_ocr_status()
        self.assertIn(status["mode"], {"tesseract", "vision_llm", "unavailable"})

        started = start_periodic_website_sync(interval_hours=24.0, run_immediately=False)
        try:
            self.assertTrue(started)
            self.assertTrue(get_sync_status()["running"])
        finally:
            stop_periodic_website_sync()
        self.assertFalse(get_sync_status()["running"])

    def test_eval_questions_include_telugu_cases(self) -> None:
        import json

        questions = json.loads((Path(__file__).resolve().parents[1] / "evals" / "questions.json").read_text(encoding="utf-8"))
        te_questions = [q for q in questions if q.get("lang") == "te"]
        self.assertGreaterEqual(len(te_questions), 6)


if __name__ == "__main__":
    unittest.main()
