import unittest
from urllib.error import URLError
from unittest.mock import patch

from modules.generator import LLMError, REFUSAL, call_llm, generate_answer
from modules.models import RetrievedDocument


class GenerateAnswerTests(unittest.TestCase):
    def setUp(self):
        self.docs = [RetrievedDocument(text="Total is 10.", source="budget", chunk_id=0)]

    def test_returns_citations_for_cited_answer(self):
        result = generate_answer("q", self.docs, lambda system, prompt: "It is 10 [1].")
        self.assertEqual(result["citations"], [1])

    def test_refuses_uncited_answer(self):
        result = generate_answer("q", self.docs, lambda system, prompt: "It is 10.")
        self.assertEqual(result["answer"], REFUSAL)

    def test_refuses_invalid_citation(self):
        result = generate_answer("q", self.docs, lambda system, prompt: "It is 10 [7].")
        self.assertEqual(result["answer"], REFUSAL)

    def test_refuses_without_documents(self):
        result = generate_answer("q", [], lambda system, prompt: "x [1]")
        self.assertEqual(result["answer"], REFUSAL)

    @patch("modules.generator.urllib.request.urlopen", side_effect=URLError("offline"))
    def test_reports_unavailable_llm(self, _urlopen):
        with self.assertRaises(LLMError):
            call_llm("system", "question")


if __name__ == "__main__":
    unittest.main()
