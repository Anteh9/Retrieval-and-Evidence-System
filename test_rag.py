import unittest
from unittest.mock import patch

from modules.generator import LLMError
from modules.models import RetrievedDocument
from modules.rag import RAGPipeline


class FakeEngine:
    def __init__(self, documents):
        self.documents = documents
        self.last_request = None

    def retrieve(self, query, k, use_expansion):
        self.last_request = (query, k, use_expansion)
        return self.documents


class RAGPipelineTests(unittest.TestCase):
    def test_extracts_supported_budget_answer_with_matching_passage_citation(self):
        document = RetrievedDocument(
            text=(
                "Appendix 4A 2025 Social Sector Summary "
                "Ministry of Education 1 2 3 4 5 6"
            ),
            source="budget_text",
            chunk_id=0,
            vector_score=0.9,
        )
        pipeline = RAGPipeline(FakeEngine([document]))

        with patch("modules.rag.generate_answer") as generate:
            response = pipeline.ask("What was allocated to education in the 2025 budget?")

        self.assertTrue(response["supported"])
        self.assertEqual(response["citations"], [1])
        self.assertIn("[1]", response["answer"])
        generate.assert_not_called()

    def test_unsupported_query_does_not_call_the_language_model(self):
        pipeline = RAGPipeline(FakeEngine([]))

        with patch("modules.rag.generate_answer") as generate:
            response = pipeline.ask("Who is the best footballer?")

        self.assertFalse(response["supported"])
        self.assertIsNone(response["answer"])
        self.assertIsNotNone(response["message"])
        generate.assert_not_called()

    def test_supported_question_uses_generator_and_reports_generation_errors(self):
        document = RetrievedDocument(
            text="The 2025 budget covers Ghana's public finances.",
            source="budget_text",
            chunk_id=0,
            vector_score=0.9,
        )
        pipeline = RAGPipeline(FakeEngine([document]))

        with patch("modules.rag.generate_answer", return_value={
            "answer": "It covers public finances [1].",
            "citations": [1],
        }) as generate:
            response = pipeline.ask("What does the Ghana budget cover?")

        self.assertEqual(response["answer"], "It covers public finances [1].")
        self.assertEqual(response["citations"], [1])
        generate.assert_called_once_with("What does the Ghana budget cover?", [document])

    def test_llm_failure_is_returned_without_discarding_retrieved_evidence(self):
        document = RetrievedDocument(
            text="The 2025 budget covers Ghana's public finances.",
            source="budget_text",
            chunk_id=0,
            vector_score=0.9,
        )
        pipeline = RAGPipeline(FakeEngine([document]))

        with patch("modules.rag.generate_answer", side_effect=LLMError("Ollama is offline.")):
            response = pipeline.ask("What does the Ghana budget cover?")

        self.assertEqual(response["generation_error"], "Ollama is offline.")
        self.assertIsNone(response["answer"])
        self.assertEqual(response["results"], [document])


if __name__ == "__main__":
    unittest.main()
