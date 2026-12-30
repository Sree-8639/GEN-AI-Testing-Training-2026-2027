import tempfile
import unittest
from pathlib import Path

from app.ingestion import load_documents, parse_college_overview


class LoadDocumentsTests(unittest.TestCase):
    def test_loads_non_empty_text_files_in_name_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            (data_dir / "second.txt").write_text(" second ", encoding="utf-8")
            (data_dir / "empty.txt").write_text(" \n ", encoding="utf-8")
            (data_dir / "first.txt").write_text("first", encoding="utf-8")

            documents = load_documents(data_dir)

        self.assertEqual(
            [document.page_content for document in documents],
            ["first", "second"],
        )
        self.assertEqual(
            [document.metadata["source"] for document in documents],
            ["first.txt", "second.txt"],
        )

    def test_raises_when_no_non_empty_text_files_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            (Path(temporary_directory) / "empty.txt").write_text(
                "  ", encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "No non-empty .txt or supported document files"):
                load_documents(temporary_directory)

    def test_parse_college_overview_deduplicates_programs_and_extracts_directory(self) -> None:
        overview = parse_college_overview()

        self.assertEqual(overview["stats"]["total_programs"], 19)
        self.assertEqual(overview["stats"]["total_intake"], 1776)
        self.assertEqual(overview["stats"]["hod_count"], 8)
        self.assertEqual(len(overview["society_members"]), 16)
        names = [profile["name"] for profile in overview["leadership"]]
        self.assertIn("Dr. Chunduri Rambabu", names)
        self.assertIn("Sri. Checka Apparao", names)


if __name__ == "__main__":
    unittest.main()
