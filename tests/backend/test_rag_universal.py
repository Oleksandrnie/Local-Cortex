"""Synthetic contracts for domain-neutral retrieval and empty knowledge bases."""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from backend.apps.rag import embeddings, retrieval
from backend.apps.rag import service as rag_service


class UniversalRetrievalTestCase(unittest.TestCase):
    def test_source_framing_and_repeated_output_format_are_not_missing_facts(self) -> None:
        query = (
            "According to my RAG sources, what is the observatory calibration marker? "
            "Return the marker only."
        )
        facets = retrieval.split_query_facets(query)
        self.assertEqual(
            [item["query"] for item in facets], ["what is the observatory calibration marker"]
        )
        chunks = [
            {
                "chunk_id": 1,
                "source_id": "observatory.md",
                "content": "The observatory calibration marker is QZ-4821.",
                "document_metadata": {},
            }
        ]
        ranked = retrieval.rank_hybrid(
            chunks, query, top_k=3, dense_score=lambda _: 0.0, strategy="lexical_v1"
        )
        diagnostics = retrieval.evidence_diagnostics(query, ranked)
        self.assertEqual(diagnostics["overall_status"], "supported")
        self.assertEqual(len(diagnostics["facet_coverage"]), 1)
        self.assertEqual(
            diagnostics["facet_coverage"][0]["evidence"][0]["source_id"], "observatory.md"
        )

    def test_output_directives_keep_new_facts_negations_and_standalone_requests(self) -> None:
        primary = "What is the observatory calibration marker?"
        for suffix in (
            "Return the owner only.",
            "Return not the marker only.",
            "What is the owner?",
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(len(retrieval.split_query_facets(f"{primary} {suffix}")), 2)
        for query in ("Return the marker only.", "According to my RAG sources"):
            with self.subTest(query=query):
                self.assertEqual(len(retrieval.split_query_facets(query)), 1)
        query = f"According to my RAG sources, {primary} Return the owner only."
        chunks = [
            {
                "chunk_id": 1,
                "source_id": "observatory.md",
                "content": "The observatory calibration marker is QZ-4821.",
                "document_metadata": {},
            }
        ]
        ranked = retrieval.rank_hybrid(
            chunks, query, top_k=3, dense_score=lambda _: 0.0, strategy="lexical_v1"
        )
        self.assertEqual(retrieval.evidence_diagnostics(query, ranked)["overall_status"], "partial")

    def test_scaffolding_filter_is_independent_of_factual_subject(self) -> None:
        for subject in (
            "orchid irrigation interval",
            "turbine inspection code",
            "archive accession number",
        ):
            with self.subTest(subject=subject):
                query = f"Based on the uploaded documents, what is the {subject}? Return the {subject} only."
                self.assertEqual(
                    [item["query"] for item in retrieval.split_query_facets(query)],
                    [f"what is the {subject}"],
                )
        self.assertEqual(
            len(
                retrieval.split_query_facets(
                    "According to my RAG sources about orchids, what is the irrigation interval?"
                )
            ),
            2,
        )

    def test_source_labels_do_not_change_content_relevance(self) -> None:
        cases = (
            ("observatory", "observatory calibration marker"),
            ("botany", "orchid irrigation interval"),
            ("archive", "archive accession number"),
            ("procedure", "turbine inspection code"),
        )
        for source_kind, query in cases:
            with self.subTest(source_kind=source_kind):
                chunk = {
                    "chunk_id": 1,
                    "source_id": "synthetic-notes.md",
                    "content": query,
                    "document_metadata": {"source_kind": "knowledge_base"},
                }
                ordinary = retrieval.rank_hybrid(
                    [chunk], query, top_k=1, dense_score=lambda _: 0.0, strategy="lexical_v1"
                )
                labelled = retrieval.rank_hybrid(
                    [{**chunk, "document_metadata": {"source_kind": source_kind}}],
                    query,
                    top_k=1,
                    dense_score=lambda _: 0.0,
                    strategy="lexical_v1",
                )
                self.assertEqual(len(ordinary), 1)
                self.assertEqual(labelled[0]["retrieval"], ordinary[0]["retrieval"])
                self.assertEqual(labelled[0]["score"], ordinary[0]["score"])

    def test_unrelated_labelled_source_does_not_displace_matching_evidence(self) -> None:
        chunks = [
            {
                "chunk_id": 1,
                "source_id": "notes.md",
                "content": "Observatory calibration interval is four days.",
                "document_metadata": {"source_kind": "knowledge_base"},
            },
            {
                "chunk_id": 2,
                "source_id": "other.md",
                "content": "Orchids grow under diffuse light.",
                "document_metadata": {"source_kind": "observatory"},
            },
        ]
        result = retrieval.rank_hybrid(
            chunks,
            "Observatory calibration interval",
            top_k=2,
            dense_score=lambda _: 0.0,
            strategy="lexical_v1",
        )
        self.assertEqual([item["source_id"] for item in result], ["notes.md"])

    def test_empty_knowledge_base_returns_not_found_without_embedding_query(self) -> None:
        provider = Mock()
        provider.descriptor = embeddings.LocalHashEmbeddingProvider().descriptor
        with patch.object(rag_service, "_current_generation_chunks", return_value=[]):
            result = rag_service.search_with_diagnostics(
                1,
                "Observatory calibration",
                strategy="hybrid_v2",
                embedding_provider=provider,
            )
        self.assertEqual(result["results"], [])
        self.assertEqual(result["diagnostics"]["overall_status"], "not_found")
        provider.embed.assert_not_called()
        snapshot = rag_service.build_context_snapshot([], diagnostics=result["diagnostics"])
        self.assertEqual(snapshot["evidence_manifest"], [])
        self.assertNotIn("PROVENANCE_JSON", snapshot["context"])

    def test_removed_or_unknown_strategies_use_current_diagnostics(self) -> None:
        for strategy in ("legacy", "hybrid_v1", "unknown"):
            with self.subTest(strategy=strategy):
                with patch.object(rag_service.db, "get_app_setting", return_value=strategy):
                    self.assertEqual(rag_service.retrieval_strategy(), "hybrid_v2")
                result = rag_service.search_with_diagnostics(1, "", strategy=strategy)
                self.assertEqual(result["strategy"], "hybrid_v2")
                self.assertEqual(result["diagnostics"]["overall_status"], "not_found")
                self.assertIn("facet_coverage", result["diagnostics"])


if __name__ == "__main__":
    unittest.main()
