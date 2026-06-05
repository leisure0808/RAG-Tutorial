"""Tests for app.py helper functions and Flask API endpoints"""

import json
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document as LCDocument

import app
from app import (
    get_session_messages, add_session_message,
    build_messages_with_context, MAX_CONTEXT_TURNS,
    load_chat_history, save_chat_history,
)


# ============ TIER 1: Session Memory ============

class TestSessionMemory:
    """Test session-based conversation memory"""

    def setup_method(self):
        """Clear conversation memory before each test"""
        app.conversation_memory.clear()

    def test_get_empty_session(self):
        messages = get_session_messages("nonexistent")
        assert messages == []

    def test_add_and_get_messages(self):
        add_session_message("s1", "user", "Hello")
        add_session_message("s1", "assistant", "Hi there")
        messages = get_session_messages("s1")
        assert len(messages) == 2
        assert messages[0] == {"role": "user", "content": "Hello"}
        assert messages[1] == {"role": "assistant", "content": "Hi there"}

    def test_max_context_trimming(self):
        """Messages should be trimmed to MAX_CONTEXT_TURNS * 2"""
        session_id = "trim_test"
        max_msgs = MAX_CONTEXT_TURNS * 2
        # Add more messages than the limit
        for i in range(max_msgs + 4):
            add_session_message(session_id, "user", f"msg {i}")
        messages = get_session_messages(session_id)
        assert len(messages) == max_msgs
        # Should keep the most recent messages
        assert messages[0]["content"] == "msg 4"
        assert messages[-1]["content"] == f"msg {max_msgs + 3}"

    def test_separate_sessions(self):
        add_session_message("s1", "user", "session 1")
        add_session_message("s2", "user", "session 2")
        assert len(get_session_messages("s1")) == 1
        assert len(get_session_messages("s2")) == 1
        assert get_session_messages("s1")[0]["content"] == "session 1"

    def test_clear_session(self):
        add_session_message("s1", "user", "Hello")
        if "s1" in app.conversation_memory:
            del app.conversation_memory["s1"]
        assert get_session_messages("s1") == []


class TestBuildMessagesWithContext:
    """Test message building for Ollama API"""

    def setup_method(self):
        app.conversation_memory.clear()

    def test_basic_structure(self):
        messages = build_messages_with_context("s1", "some context", "What is RAG?")
        assert len(messages) >= 2
        # First message should be system
        assert messages[0]["role"] == "system"
        assert "some context" in messages[0]["content"]
        # Last message should be the user query
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "What is RAG?"

    def test_includes_conversation_history(self):
        add_session_message("s1", "user", "What is FAISS?")
        add_session_message("s1", "assistant", "FAISS is a vector search library")
        messages = build_messages_with_context("s1", "context info", "How about BM25?")
        # system + 2 history + current query = 4
        assert len(messages) == 4
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "What is FAISS?"
        assert messages[2]["role"] == "assistant"
        assert messages[3]["role"] == "user"
        assert messages[3]["content"] == "How about BM25?"

    def test_no_history(self):
        messages = build_messages_with_context("s1", "context", "query")
        # system + user query = 2
        assert len(messages) == 2


# ============ TIER 2: File I/O ============

class TestLoadTextFile:
    """Test text file loading from main.py"""

    def test_load_text_file(self, tmp_path):
        from main import load_text_file
        # Create a temp text file
        test_file = tmp_path / "test.txt"
        test_file.write_text("第一段内容\n\n第二段内容\n\n第三段内容", encoding="utf-8")
        docs = load_text_file(str(test_file), "test.txt")
        assert len(docs) > 0
        assert all(isinstance(d, LCDocument) for d in docs)
        assert all(d.metadata["source"] == "test.txt" for d in docs)

    def test_empty_file(self, tmp_path):
        from main import load_text_file
        test_file = tmp_path / "empty.txt"
        test_file.write_text("   \n  \n  ", encoding="utf-8")
        docs = load_text_file(str(test_file), "empty.txt")
        assert docs == []

    def test_long_chunk_filtered(self, tmp_path):
        from main import load_text_file
        # Create a file with a very long line (>2000 chars)
        test_file = tmp_path / "long.txt"
        test_file.write_text("A" * 3000, encoding="utf-8")
        docs = load_text_file(str(test_file), "long.txt")
        # Chunks > 2000 chars should be filtered
        for doc in docs:
            assert len(doc.page_content) <= 2000


class TestChatHistory:
    """Test chat history load/save"""

    def test_save_and_load(self, tmp_path, monkeypatch):
        history_file = str(tmp_path / "chat_history.json")
        monkeypatch.setattr("app.CHAT_HISTORY_FILE", history_file)

        history = [
            {"timestamp": "2026-01-01T00:00:00", "query": "test", "answer": "ok"}
        ]
        save_chat_history(history)
        loaded = load_chat_history()
        assert len(loaded) == 1
        assert loaded[0]["query"] == "test"

    def test_load_missing_file(self, tmp_path, monkeypatch):
        history_file = str(tmp_path / "nonexistent.json")
        monkeypatch.setattr("app.CHAT_HISTORY_FILE", history_file)
        loaded = load_chat_history()
        assert loaded == []

    def test_max_history_items(self, tmp_path, monkeypatch):
        history_file = str(tmp_path / "chat_history.json")
        monkeypatch.setattr("app.CHAT_HISTORY_FILE", history_file)

        # Create more than MAX_HISTORY_ITEMS entries
        from app import MAX_HISTORY_ITEMS
        history = [{"query": f"q{i}"} for i in range(MAX_HISTORY_ITEMS + 50)]
        save_chat_history(history)
        loaded = load_chat_history()
        assert len(loaded) == MAX_HISTORY_ITEMS
        # Should keep the most recent
        assert loaded[0]["query"] == f"q{50}"


# ============ TIER 4: Flask API ============

class TestFlaskAPI:
    """Test Flask API endpoints"""

    @pytest.fixture
    def client(self):
        app.app.config["TESTING"] = True
        with app.app.test_client() as client:
            yield client

    def test_status_endpoint(self, client):
        response = client.get("/api/status")
        assert response.status_code == 200
        data = response.get_json()
        assert "initialized" in data
        assert "document_count" in data

    def test_session_clear(self, client):
        add_session_message("test_session", "user", "hello")
        response = client.post(
            "/api/session/clear",
            data=json.dumps({"session_id": "test_session"}),
            content_type="application/json"
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["success"] is True
        assert get_session_messages("test_session") == []

    def test_history_endpoint(self, client, tmp_path, monkeypatch):
        history_file = str(tmp_path / "chat_history.json")
        monkeypatch.setattr("app.CHAT_HISTORY_FILE", history_file)
        save_chat_history([{"query": "test", "answer": "ok"}])

        response = client.get("/api/history")
        assert response.status_code == 200
        data = response.get_json()
        assert data["success"] is True
        assert data["count"] == 1

    def test_history_clear(self, client, tmp_path, monkeypatch):
        history_file = str(tmp_path / "chat_history.json")
        monkeypatch.setattr("app.CHAT_HISTORY_FILE", history_file)
        save_chat_history([{"query": "test"}])

        response = client.post("/api/history/clear")
        assert response.status_code == 200
        data = response.get_json()
        assert data["success"] is True
        assert load_chat_history() == []

    def test_query_empty(self, client):
        # System not initialized returns 500, empty query returns 400
        # Either way, the request should not succeed
        response = client.post(
            "/api/query",
            data=json.dumps({"query": ""}),
            content_type="application/json"
        )
        assert response.status_code in (400, 500)

    def test_stream_query_empty(self, client):
        response = client.post(
            "/api/query/stream",
            data=json.dumps({"query": ""}),
            content_type="application/json"
        )
        assert response.status_code in (400, 500)
