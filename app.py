"""
RAG Web API Server
"""

import os
# Bypass proxy for localhost connections (Ollama)
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import pickle
import re
import json
import shutil
from datetime import datetime
from typing import List
from werkzeug.utils import secure_filename

import jieba
import ollama
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from flask_cors import CORS
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from rank_bm25 import BM25Okapi

# Import from main.py
from main import (
    INDEX_DIR, BM25_PKL, DATA_DIR, RETRIEVE_K, FUSION_K, RRF_K, SUPPORTED_EXTENSIONS,
    OllamaEmbeddings, OllamaChat, load_documents, tokenize_chinese
)

app = Flask(__name__, static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # Max 50MB upload
CORS(app)

# Global variables
vectorstore = None
bm25_data = None
documents = None
embed_model = None
llm = None

# Session conversation memory (per browser session)
# Key: session_id, Value: list of messages
conversation_memory = {}
MAX_CONTEXT_TURNS = 5  # Max number of previous Q&A pairs to include


def get_session_messages(session_id: str) -> List[dict]:
    """Get conversation history for a session"""
    return conversation_memory.get(session_id, [])


def add_session_message(session_id: str, role: str, content: str):
    """Add a message to session conversation memory"""
    if session_id not in conversation_memory:
        conversation_memory[session_id] = []
    conversation_memory[session_id].append({"role": role, "content": content})
    # Keep only last MAX_CONTEXT_TURNS * 2 messages (Q+A pairs)
    max_msgs = MAX_CONTEXT_TURNS * 2
    if len(conversation_memory[session_id]) > max_msgs:
        conversation_memory[session_id] = conversation_memory[session_id][-max_msgs:]


def build_messages_with_context(session_id: str, context: str, query: str) -> List[dict]:
    """Build Ollama messages with conversation context"""
    messages = []

    # System message with context
    messages.append({
        "role": "system",
        "content": f"你是一个基于文档的智能问答助手。请基于提供的参考上下文回答用户问题。如果上下文中没有相关信息，请说明。注意参考之前的对话历史来理解用户的追问。请用中文回答。\n\n当前参考上下文:\n{context}"
    })

    # Add conversation history (previous Q&A without context repetition)
    history = get_session_messages(session_id)
    for msg in history:
        # Only include role and content to keep messages clean
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    # Add current question
    messages.append({
        "role": "user",
        "content": query
    })

    return messages

# Chat history file
CHAT_HISTORY_FILE = "./chat_history.json"
MAX_HISTORY_ITEMS = 100  # Maximum number of conversations to keep


def load_chat_history() -> List[dict]:
    """Load chat history from file"""
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []


def save_chat_history(history: List[dict]):
    """Save chat history to file"""
    # Keep only the last MAX_HISTORY_ITEMS
    if len(history) > MAX_HISTORY_ITEMS:
        history = history[-MAX_HISTORY_ITEMS:]

    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def init_rag_system():
    """Initialize RAG system"""
    global vectorstore, bm25_data, documents, embed_model, llm

    print("Initializing RAG system...")

    # Initialize models
    embed_model = OllamaEmbeddings(model="nomic-embed-text")
    llm = OllamaChat(model="deepseek-r1:1.5b")

    # Load documents
    print("Loading documents...")
    documents = load_documents()
    print(f"Loaded {len(documents)} document chunks")

    if len(documents) == 0:
        print("Warning: No documents found!")
        return False

    # Build or load indexes
    print("Building indexes...")
    vectorstore = build_faiss_index(documents, embed_model)
    bm25_data = build_bm25_index(documents)

    print("RAG system initialized successfully!")
    return True


def build_faiss_index(documents: List[LCDocument], embed_model: OllamaEmbeddings):
    """Build or load FAISS index"""
    if os.path.exists(INDEX_DIR):
        print("Loading existing FAISS index...")
        return FAISS.load_local(
            INDEX_DIR,
            embed_model,
            allow_dangerous_deserialization=True
        )

    print("Building FAISS vector index...")
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embed_model
    )
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def build_bm25_index(documents: List[LCDocument]) -> dict:
    """Build or load BM25 index"""
    if os.path.exists(BM25_PKL):
        print("Loading existing BM25 index...")
        with open(BM25_PKL, "rb") as f:
            return pickle.load(f)

    print("Building BM25 index with Chinese segmentation...")
    doc_texts = [doc.page_content for doc in documents]
    tokenized_corpus = [tokenize_chinese(doc) for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    bm25_data = {"bm25": bm25, "doc_texts": doc_texts}
    with open(BM25_PKL, "wb") as f:
        pickle.dump(bm25_data, f)
    return bm25_data


def dense_search(vectorstore, query: str, k: int = RETRIEVE_K) -> List[dict]:
    """Perform dense vector search"""
    results = vectorstore.similarity_search_with_score(query, k=k)
    return [{"doc": doc, "score": float(score), "rank": i + 1}
            for i, (doc, score) in enumerate(results)]


def sparse_search(bm25, doc_texts: List[str], query: str,
                  documents: List[LCDocument], k: int = RETRIEVE_K) -> List[dict]:
    """Perform sparse keyword search"""
    tokenized_query = tokenize_chinese(query)
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        if scores[idx] > 0:
            results.append({
                "doc": documents[idx],
                "score": float(scores[idx]),
                "rank": rank
            })
    return results


def reciprocal_rank_fusion(results: List[List[dict]], k: int = RRF_K) -> List[dict]:
    """RRF algorithm"""
    doc_scores = {}

    for retriever_results in results:
        for rank, item in enumerate(retriever_results, start=1):
            doc_key = item["doc"].page_content
            if doc_key not in doc_scores:
                doc_scores[doc_key] = {"doc": item["doc"], "rrf_score": 0.0}
            doc_scores[doc_key]["rrf_score"] += 1.0 / (k + rank)

    fused = sorted(doc_scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return fused


def hybrid_search(vectorstore, bm25_data: dict, documents: List[LCDocument],
                  query: str) -> List[LCDocument]:
    """Perform hybrid search"""
    bm25 = bm25_data["bm25"]
    doc_texts = bm25_data["doc_texts"]

    dense_results = dense_search(vectorstore, query)
    sparse_results = sparse_search(bm25, doc_texts, query, documents)

    if not sparse_results:
        return [item["doc"] for item in dense_results[:FUSION_K]]

    fused = reciprocal_rank_fusion([dense_results, sparse_results])
    return [item["doc"] for item in fused[:FUSION_K]]


@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory('static', 'index.html')


@app.route('/api/query', methods=['POST'])
def query():
    """Handle query request"""
    global vectorstore, bm25_data, documents, llm

    if not vectorstore or not bm25_data or not documents:
        return jsonify({"error": "System not initialized"}), 500

    data = request.json
    query_text = data.get('query', '').strip()

    if not query_text:
        return jsonify({"error": "Query is required"}), 400

    try:
        # Hybrid search
        relevant_docs = hybrid_search(vectorstore, bm25_data, documents, query_text)

        # Build context
        context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

        # Build prompt
        prompt = f"""基于以下上下文回答问题。如果上下文中没有相关信息，请说明。

上下文:
{context}

---
问题: {query_text}

请用中文回答:"""

        # Generate answer
        response = llm.invoke([type('obj', (object,), {'content': prompt})])

        # Prepare sources
        sources = []
        for doc in relevant_docs:
            source_file = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            preview = doc.page_content[:150].replace('\n', ' ')
            sources.append({
                "file": source_file,
                "page": page,
                "preview": preview
            })

        # Save to chat history
        history = load_chat_history()
        history.append({
            "timestamp": datetime.now().isoformat(),
            "query": query_text,
            "answer": response,
            "sources": sources
        })
        save_chat_history(history)

        return jsonify({
            "success": True,
            "query": query_text,
            "answer": response,
            "sources": sources,
            "retrieved_count": len(relevant_docs)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/query/stream', methods=['POST'])
def query_stream():
    """Handle query request with streaming response and conversation context"""
    global vectorstore, bm25_data, documents, llm

    if not vectorstore or not bm25_data or not documents:
        return jsonify({"error": "System not initialized"}), 500

    data = request.json
    query_text = data.get('query', '').strip()
    session_id = data.get('session_id', 'default')

    if not query_text:
        return jsonify({"error": "Query is required"}), 400

    def generate():
        try:
            # Hybrid search
            relevant_docs = hybrid_search(vectorstore, bm25_data, documents, query_text)

            # Prepare sources
            sources = []
            for doc in relevant_docs:
                source_file = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page")
                preview = doc.page_content[:150].replace('\n', ' ')
                sources.append({
                    "file": source_file,
                    "page": page,
                    "preview": preview
                })

            # Send sources first
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

            # Build context
            context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

            # Build messages with conversation context
            messages = build_messages_with_context(session_id, context, query_text)

            # Add user message to session memory
            add_session_message(session_id, "user", query_text)

            # Stream response from Ollama
            full_response = ""
            stream = ollama.chat(
                model='deepseek-r1:1.5b',
                messages=messages,
                stream=True
            )

            for chunk in stream:
                content = chunk.get('message', {}).get('content', '')
                if content:
                    full_response += content
                    yield f"data: {json.dumps({'type': 'token', 'content': content}, ensure_ascii=False)}\n\n"

            # Send done signal with full response
            yield f"data: {json.dumps({'type': 'done', 'answer': full_response}, ensure_ascii=False)}\n\n"

            # Add assistant response to session memory
            add_session_message(session_id, "assistant", full_response)

            # Save to chat history
            history = load_chat_history()
            history.append({
                "timestamp": datetime.now().isoformat(),
                "query": query_text,
                "answer": full_response,
                "sources": sources,
                "session_id": session_id
            })
            save_chat_history(history)

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'Connection': 'keep-alive'
        }
    )


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get chat history"""
    history = load_chat_history()
    return jsonify({
        "success": True,
        "history": history,
        "count": len(history)
    })


@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    """Clear chat history"""
    save_chat_history([])
    return jsonify({
        "success": True,
        "message": "Chat history cleared"
    })


@app.route('/api/session/clear', methods=['POST'])
def clear_session():
    """Clear conversation memory for a session"""
    data = request.json or {}
    session_id = data.get('session_id', 'default')
    if session_id in conversation_memory:
        del conversation_memory[session_id]
    return jsonify({
        "success": True,
        "message": f"Session {session_id} cleared"
    })


@app.route('/api/history/export', methods=['GET'])
def export_history():
    """Export chat history as markdown"""
    history = load_chat_history()

    if not history:
        return jsonify({"error": "No chat history to export"}), 400

    # Build markdown content
    md_content = "# RAG 智能问答系统 - 聊天记录导出\n\n"
    md_content += f"导出时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    md_content += f"共 {len(history)} 条对话记录\n\n"
    md_content += "---\n\n"

    for i, item in enumerate(history, 1):
        md_content += f"## 对话 {i}\n\n"
        md_content += f"**时间**: {item.get('timestamp', 'N/A')}\n\n"
        md_content += f"**问题**: {item.get('query', 'N/A')}\n\n"
        md_content += f"**回答**:\n\n{item.get('answer', 'N/A')}\n\n"

        sources = item.get('sources', [])
        if sources:
            md_content += "**参考来源**:\n\n"
            for j, source in enumerate(sources, 1):
                page_info = f" (第 {source['page']} 页)" if source.get('page') else ""
                md_content += f"{j}. [{source['file']}]({source['file']}){page_info}\n"
            md_content += "\n"

        md_content += "---\n\n"

    # Save to file
    export_filename = f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    export_path = os.path.join(".", export_filename)

    with open(export_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    return jsonify({
        "success": True,
        "filename": export_filename,
        "content": md_content,
        "count": len(history)
    })


@app.route('/api/history/export/<filename>', methods=['GET'])
def download_export(filename):
    """Download exported chat history file"""
    return send_from_directory('.', filename, as_attachment=True)


@app.route('/api/documents', methods=['GET'])
def list_documents():
    """List all documents in data directory"""
    if not os.path.exists(DATA_DIR):
        return jsonify({"documents": [], "count": 0})

    documents = []
    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)
        if os.path.isfile(file_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                stat = os.stat(file_path)
                documents.append({
                    "name": filename,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "type": ext[1:].upper()
                })

    return jsonify({
        "success": True,
        "documents": documents,
        "count": len(documents)
    })


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload a document file"""
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    # Check file extension
    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
        }), 400

    # Ensure data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    # Save file
    file_path = os.path.join(DATA_DIR, filename)
    file.save(file_path)

    return jsonify({
        "success": True,
        "message": f"File '{filename}' uploaded successfully",
        "filename": filename,
        "size": os.path.getsize(file_path)
    })


@app.route('/api/documents/<filename>', methods=['DELETE'])
def delete_document(filename):
    """Delete a document file"""
    filename = secure_filename(filename)
    file_path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    try:
        os.remove(file_path)
        return jsonify({
            "success": True,
            "message": f"File '{filename}' deleted successfully"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Get system status"""
    return jsonify({
        "initialized": vectorstore is not None,
        "document_count": len(documents) if documents else 0,
        "index_exists": os.path.exists(INDEX_DIR),
        "bm25_exists": os.path.exists(BM25_PKL)
    })


@app.route('/api/rebuild', methods=['POST'])
def rebuild():
    """Rebuild indexes"""
    global vectorstore, bm25_data, documents

    try:
        # Reload documents
        documents = load_documents()

        if len(documents) == 0:
            return jsonify({"error": "No documents found"}), 400

        # Rebuild indexes
        vectorstore = build_faiss_index(documents, embed_model, force=True)
        bm25_data = build_bm25_index(documents, force=True)

        return jsonify({
            "success": True,
            "document_count": len(documents)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def build_faiss_index(documents: List[LCDocument], embed_model: OllamaEmbeddings, force: bool = False):
    """Build FAISS index with force rebuild option"""
    if force and os.path.exists(INDEX_DIR):
        import shutil
        shutil.rmtree(INDEX_DIR)

    if os.path.exists(INDEX_DIR):
        return FAISS.load_local(
            INDEX_DIR,
            embed_model,
            allow_dangerous_deserialization=True
        )

    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embed_model
    )
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def build_bm25_index(documents: List[LCDocument], force: bool = False) -> dict:
    """Build BM25 index with force rebuild option"""
    if force and os.path.exists(BM25_PKL):
        os.remove(BM25_PKL)

    if os.path.exists(BM25_PKL):
        with open(BM25_PKL, "rb") as f:
            return pickle.load(f)

    doc_texts = [doc.page_content for doc in documents]
    tokenized_corpus = [tokenize_chinese(doc) for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    bm25_data = {"bm25": bm25, "doc_texts": doc_texts}
    with open(BM25_PKL, "wb") as f:
        pickle.dump(bm25_data, f)
    return bm25_data


if __name__ == '__main__':
    # Initialize RAG system
    if init_rag_system():
        print("\nStarting web server...")
        print("Open http://localhost:5000 in your browser")
        from werkzeug.serving import WSGIRequestHandler
        WSGIRequestHandler.protocol_version = "HTTP/1.1"
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    else:
        print("Failed to initialize RAG system!")
