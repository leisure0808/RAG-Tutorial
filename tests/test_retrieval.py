"""Tests for core retrieval functions in main.py"""

import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document as LCDocument
from rank_bm25 import BM25Okapi

from main import (
    tokenize_chinese, reciprocal_rank_fusion,
    dense_search, sparse_search, RETRIEVE_K, RRF_K, FUSION_K
)


# ============ TIER 1: Pure Functions ============

class TestTokenizeChinese:
    """Test Chinese tokenization function"""

    def test_chinese_sentence(self):
        tokens = tokenize_chinese("检索增强生成是一种技术")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # Should contain meaningful Chinese words
        assert "检索" in tokens or "增强" in tokens or "生成" in tokens

    def test_filters_punctuation(self):
        tokens = tokenize_chinese("你好，世界！")
        # Punctuation marks should be filtered out
        assert "，" not in tokens
        assert "！" not in tokens

    def test_english_and_chinese_mixed(self):
        tokens = tokenize_chinese("RAG技术很强大")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # Should contain both English and Chinese tokens
        assert any(t.isalpha() for t in tokens)

    def test_empty_string(self):
        tokens = tokenize_chinese("")
        assert tokens == []

    def test_only_punctuation(self):
        tokens = tokenize_chinese("，。！？")
        assert tokens == []

    def test_lowercase_conversion(self):
        tokens = tokenize_chinese("Hello WORLD")
        # All tokens should be lowercase
        for token in tokens:
            assert token == token.lower()


class TestReciprocalRankFusion:
    """Test RRF fusion algorithm"""

    def _make_result(self, content, rank):
        """Helper to create a result dict"""
        return {"doc": LCDocument(page_content=content), "score": 1.0, "rank": rank}

    def test_single_list(self):
        results = [[self._make_result("doc1", 1), self._make_result("doc2", 2)]]
        fused = reciprocal_rank_fusion(results)
        assert len(fused) == 2
        # doc1 has rank 1, doc2 has rank 2, so doc1 should have higher RRF score
        assert fused[0]["doc"].page_content == "doc1"
        assert fused[0]["rrf_score"] > fused[1]["rrf_score"]

    def test_overlapping_documents(self):
        """When the same doc object appears in both lists, RRF scores should add up"""
        shared_doc = LCDocument(page_content="shared_doc")
        list1 = [{"doc": shared_doc, "score": 1.0, "rank": 1}]
        list2 = [{"doc": shared_doc, "score": 1.0, "rank": 1}]
        fused = reciprocal_rank_fusion([list1, list2])
        assert len(fused) == 1
        # RRF uses enumerate position (start=1), not item["rank"]
        # Both lists have shared_doc at position 1
        expected_score = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 1)
        assert abs(fused[0]["rrf_score"] - expected_score) < 1e-10

    def test_empty_input(self):
        fused = reciprocal_rank_fusion([])
        assert fused == []

    def test_empty_result_lists(self):
        fused = reciprocal_rank_fusion([[], []])
        assert fused == []

    def test_sorted_by_score_descending(self):
        # doc1: rank1 in list1, rank1 in list2 -> highest score
        # doc2: rank2 in list1 only -> lower score
        # doc3: rank2 in list2 only -> lower score
        list1 = [self._make_result("doc1", 1), self._make_result("doc2", 2)]
        list2 = [self._make_result("doc1", 1), self._make_result("doc3", 2)]
        fused = reciprocal_rank_fusion([list1, list2])
        # doc1 should be first (appears in both lists)
        assert fused[0]["doc"].page_content == "doc1"
        # All scores should be in descending order
        for i in range(len(fused) - 1):
            assert fused[i]["rrf_score"] >= fused[i + 1]["rrf_score"]

    def test_custom_k_parameter(self):
        doc_content = "test_doc"
        list1 = [self._make_result(doc_content, 1)]
        fused = reciprocal_rank_fusion([list1], k=10)
        expected = 1.0 / (10 + 1)
        assert abs(fused[0]["rrf_score"] - expected) < 1e-10


class TestDenseSearch:
    """Test FAISS dense search with mocked vectorstore"""

    def test_returns_correct_format(self):
        mock_vs = MagicMock()
        mock_vs.similarity_search_with_score.return_value = [
            (LCDocument(page_content="doc1"), 0.5),
            (LCDocument(page_content="doc2"), 0.8),
        ]
        results = dense_search(mock_vs, "test query", k=2)
        assert len(results) == 2
        assert results[0]["doc"].page_content == "doc1"
        assert results[0]["score"] == 0.5
        assert results[0]["rank"] == 1
        assert results[1]["rank"] == 2

    def test_empty_results(self):
        mock_vs = MagicMock()
        mock_vs.similarity_search_with_score.return_value = []
        results = dense_search(mock_vs, "test query")
        assert results == []

    def test_passes_k_parameter(self):
        mock_vs = MagicMock()
        mock_vs.similarity_search_with_score.return_value = []
        dense_search(mock_vs, "test query", k=5)
        mock_vs.similarity_search_with_score.assert_called_once_with("test query", k=5)


class TestSparseSearch:
    """Test BM25 sparse search with real small index"""

    @pytest.fixture
    def bm25_setup(self):
        """Create a small BM25 index for testing"""
        docs = [
            LCDocument(page_content="检索增强生成是一种结合检索和生成的技术"),
            LCDocument(page_content="向量数据库用于存储和检索高维向量"),
            LCDocument(page_content="BM25是一种经典的信息检索算法"),
        ]
        doc_texts = [doc.page_content for doc in docs]
        tokenized_corpus = [tokenize_chinese(doc) for doc in doc_texts]
        bm25 = BM25Okapi(tokenized_corpus)
        return bm25, doc_texts, docs

    def test_returns_correct_format(self, bm25_setup):
        bm25, doc_texts, docs = bm25_setup
        results = sparse_search(bm25, doc_texts, "检索技术", docs, k=3)
        assert len(results) > 0
        for r in results:
            assert "doc" in r
            assert "score" in r
            assert "rank" in r
            assert r["score"] > 0

    def test_filters_zero_scores(self, bm25_setup):
        bm25, doc_texts, docs = bm25_setup
        # Query about something unrelated should return few/no results
        results = sparse_search(bm25, doc_texts, "天气预报", docs, k=3)
        for r in results:
            assert r["score"] > 0

    def test_relevant_query_returns_results(self, bm25_setup):
        bm25, doc_texts, docs = bm25_setup
        results = sparse_search(bm25, doc_texts, "检索增强生成", docs, k=3)
        assert len(results) > 0
        # The first doc about RAG should be most relevant
        assert results[0]["doc"].page_content == docs[0].page_content

    def test_rank_starts_at_1(self, bm25_setup):
        bm25, doc_texts, docs = bm25_setup
        results = sparse_search(bm25, doc_texts, "检索", docs, k=3)
        if results:
            assert results[0]["rank"] == 1


# ============ TIER 3: Integration with mocking ============

class TestHybridSearch:
    """Test hybrid search with mocked sub-functions"""

    def test_fusion_when_both_return_results(self, monkeypatch):
        from main import hybrid_search

        dense_results = [
            {"doc": LCDocument(page_content="dense_doc1"), "score": 0.5, "rank": 1},
            {"doc": LCDocument(page_content="dense_doc2"), "score": 0.8, "rank": 2},
        ]
        sparse_results = [
            {"doc": LCDocument(page_content="sparse_doc1"), "score": 1.5, "rank": 1},
        ]

        monkeypatch.setattr("main.dense_search", lambda *a, **kw: dense_results)
        monkeypatch.setattr("main.sparse_search", lambda *a, **kw: sparse_results)

        bm25_data = {"bm25": MagicMock(), "doc_texts": []}
        docs = [LCDocument(page_content="x")]
        result = hybrid_search(MagicMock(), bm25_data, docs, "test")

        assert len(result) <= FUSION_K
        assert all(isinstance(d, LCDocument) for d in result)

    def test_fallback_to_dense_when_sparse_empty(self, monkeypatch):
        from main import hybrid_search

        dense_results = [
            {"doc": LCDocument(page_content="doc1"), "score": 0.5, "rank": 1},
            {"doc": LCDocument(page_content="doc2"), "score": 0.8, "rank": 2},
        ]

        monkeypatch.setattr("main.dense_search", lambda *a, **kw: dense_results)
        monkeypatch.setattr("main.sparse_search", lambda *a, **kw: [])

        bm25_data = {"bm25": MagicMock(), "doc_texts": []}
        docs = [LCDocument(page_content="x")]
        result = hybrid_search(MagicMock(), bm25_data, docs, "test")

        # Should fallback to dense results
        assert len(result) > 0
        assert result[0].page_content == "doc1"


class TestRagQuery:
    """Test full RAG pipeline with mocking"""

    def test_returns_response_and_sources(self, monkeypatch):
        from main import rag_query

        mock_docs = [LCDocument(page_content="RAG is a retrieval augmented generation technique")]
        monkeypatch.setattr("main.hybrid_search", lambda *a, **kw: mock_docs)

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = "RAG是一种检索增强生成技术"

        result = rag_query("什么是RAG", MagicMock(), MagicMock(), [], mock_llm)
        response, sources = result
        assert response == "RAG是一种检索增强生成技术"
        assert len(sources) == 1
