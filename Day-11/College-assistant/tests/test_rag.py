import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from app.rag import (
    DEFAULT_GROQ_MODEL,
    GROK_BASE_URL,
    GROQ_BASE_URL,
    GrokChatModel,
    OpenAICompatibleChatModel,
    SQLiteVectorStore,
    _split_documents,
    answer_question,
    create_chat_model,
    resolve_provider_config,
)


class FakeVectorStore:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.query: str | None = None
        self.k: int | None = None

    def similarity_search(self, query: str, *, k: int) -> list[Document]:
        self.query = query
        self.k = k
        return self.documents


class FakeChatModel:
    def __init__(self) -> None:
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return "SVEC was established in 2001."


class FakeResponses:
    def __init__(self) -> None:
        self.request = None

    def create(self, **request):
        self.request = request
        return SimpleNamespace(output_text="Grok answer")


class FakeCompletions:
    def __init__(self) -> None:
        self.request = None

    def create(self, **request):
        self.request = request
        if request.get("stream"):
            return iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Groq "))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="answer"))]
                    ),
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Groq answer"))]
        )


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()
        self.chat = SimpleNamespace(completions=FakeCompletions())


class AnswerQuestionTests(unittest.TestCase):
    def test_answers_from_retrieved_context_and_returns_unique_sources(self) -> None:
        store = FakeVectorStore(
            [
                Document(
                    page_content="The college was established in 2001.",
                    metadata={"source": "college_details.txt", "section": "About SVEC"},
                ),
                Document(
                    page_content="Established by the educational society.",
                    metadata={"source": "college_details.txt", "section": "About SVEC"},
                ),
            ]
        )
        chat = FakeChatModel()

        result = answer_question("  When was SVEC established?  ", store, chat)

        self.assertEqual(store.query, "When was SVEC established?")
        self.assertEqual(store.k, 4)
        self.assertIn(
            "The college was established in 2001.",
            chat.messages[1]["content"],
        )
        self.assertEqual(result.answer, "SVEC was established in 2001.")
        self.assertEqual(result.sources, ["college_details.txt"])

    def test_returns_grounded_fallback_when_retrieval_is_empty(self) -> None:
        store = FakeVectorStore([])
        chat = FakeChatModel()

        result = answer_question("What is the answer?", store, chat)

        self.assertEqual(result.sources, [])
        self.assertIn("does not specify", result.answer)
        self.assertIsNone(chat.messages)

    def test_rejects_empty_question(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            answer_question("  ", FakeVectorStore([]), FakeChatModel())

    def test_sqlite_vector_store_indexes_persists_and_ranks_chunks(self) -> None:
        documents = [
            Document(
                page_content="Engineering programs are offered.",
                metadata={"source": "college_details.txt", "section": "Programs"},
            ),
            Document(
                page_content="Contact the admissions office.",
                metadata={"source": "college_details.txt", "section": "Contact"},
            ),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "index.sqlite3"
            store = SQLiteVectorStore(database_path)
            store.index(documents, "same-source")

            reloaded_store = SQLiteVectorStore(database_path)
            reloaded_store.index(documents, "same-source")
            results = reloaded_store.similarity_search("courses", k=1)
            unrelated_results = reloaded_store.similarity_search(
                "volcanoes and planets",
                k=4,
            )
            chunk_count = reloaded_store.count()

        self.assertEqual(chunk_count, 2)
        self.assertEqual(
            results[0].page_content,
            "Engineering programs are offered.",
        )
        self.assertEqual(unrelated_results, [])

    def test_follow_up_context_is_used_for_retrieval_and_chat(self) -> None:
        store = FakeVectorStore(
            [
                Document(
                    page_content="The annual fee is ₹77,200.",
                    metadata={"source": "college_details.txt", "section": "B.Tech Programs"},
                )
            ]
        )
        chat = FakeChatModel()

        answer_question(
            "How much is it?",
            store,
            chat,
            history=[
                {"role": "user", "content": "What is the B.Tech annual fee?"},
                {"role": "assistant", "content": "I found fee details."},
            ],
        )

        self.assertIn("B.Tech annual fee", store.query)
        self.assertEqual(chat.messages[2]["role"], "assistant")

    def test_unrelated_history_does_not_pollute_retrieval_query(self) -> None:
        store = FakeVectorStore(
            [
                Document(
                    page_content="SVEC has a 25-acre campus.",
                    metadata={"source": "college_details.txt", "section": "SVEC at a Glance"},
                )
            ]
        )
        chat = FakeChatModel()

        answer_question(
            "What is the campus size at Sri Vasavi Engineering College?",
            store,
            chat,
            history=[
                {"role": "user", "content": "Who is the Principal of SVEC?"},
                {"role": "assistant", "content": "Dr. Chunduri Rambabu."},
            ],
        )

        self.assertNotIn("Principal", store.query)

    def test_split_documents_deduplicates_repeated_tables(self) -> None:
        repeated = (
            "B.Tech Programs\n"
            "Program\tDuration\tSemesters\tIntake\tAnnual Fee\n"
            "CSE\t4 Years\t8\t300\t₹77,200/year\n\n"
            "Admissions\n12 Engineering Programs\n\n"
            "B.Tech Programs\n"
            "Program\tDuration\tSemesters\tIntake\tAnnual Fee\n"
            "CSE\t4 Years\t8\t300\t₹77,200/year\n"
        )
        chunks = _split_documents(
            [Document(page_content=repeated, metadata={"source": "test.txt"})]
        )
        btech_chunks = [c for c in chunks if "CSE\t4 Years" in c.page_content]
        self.assertEqual(len(btech_chunks), 1)

    def test_grok_chat_model_uses_xai_responses_without_server_storage(self) -> None:
        client = FakeOpenAIClient()
        model = GrokChatModel(client=client, model="grok-test")

        answer = model.invoke([{"role": "user", "content": "Hello"}])

        self.assertEqual(answer, "Grok answer")
        self.assertEqual(client.responses.request["model"], "grok-test")
        self.assertEqual(client.responses.request["store"], False)
        self.assertEqual(
            client.responses.request["input"],
            [{"role": "user", "content": "Hello"}],
        )

    def test_openai_compatible_chat_model_invokes_and_streams(self) -> None:
        client = FakeOpenAIClient()
        model = OpenAICompatibleChatModel(client=client, model="openai/gpt-oss-120b")

        self.assertEqual(model.invoke([{"role": "user", "content": "Hi"}]), "Groq answer")
        streamed = "".join(model.stream([{"role": "user", "content": "Hi"}]))
        self.assertEqual(streamed, "Groq answer")

    @patch.dict("os.environ", {"XAI_API_KEY": "test-key", "GROK_MODEL": "grok-test"}, clear=True)
    @patch("app.rag.load_dotenv")
    @patch("app.rag.OpenAI")
    def test_create_chat_model_uses_xai_key_and_official_endpoint(
        self,
        openai_client,
        _mock_dotenv,
    ) -> None:
        model = create_chat_model()

        openai_client.assert_called_once_with(
            api_key="test-key",
            base_url=GROK_BASE_URL,
        )
        self.assertIsInstance(model, GrokChatModel)
        self.assertEqual(model.model, "grok-test")

    @patch.dict("os.environ", {"XAI_API_KEY": "gsk_fake_groq_key", "GROK_MODEL": "grok-4.7"}, clear=True)
    @patch("app.rag.load_dotenv")
    def test_groq_key_in_xai_var_auto_routes_to_groq(self, _mock_dotenv) -> None:
        config = resolve_provider_config()

        self.assertEqual(config.provider, "groq")
        self.assertEqual(config.base_url, GROQ_BASE_URL)
        self.assertEqual(config.model, DEFAULT_GROQ_MODEL)
        self.assertEqual(config.api_style, "chat_completions")


if __name__ == "__main__":
    unittest.main()
