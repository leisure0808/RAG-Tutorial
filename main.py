"""
RAG Tutorial: FAISS + BM25 + RRF Hybrid Search
"""

import os
import pickle
import re
from typing import List

import jieba
import ollama
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from rank_bm25 import BM25Okapi


# ============ Configuration ============
INDEX_DIR = "./faiss_index"
BM25_PKL = "./bm25_index.pkl"
DATA_DIR = "./data"  # 数据目录，支持多个文件
RETRIEVE_K = 10  # 每路检索返回的数量（FAISS 和 BM25 各返回 10 个）
FUSION_K = 7     # 最终融合返回的数量
RRF_K = 100      # RRF 平滑参数（越大越均衡）

# 支持的文件格式
SUPPORTED_EXTENSIONS = {'.txt', '.md', '.pdf'}


# ============ Custom Embeddings Class ============
class OllamaEmbeddings(Embeddings):
    """Ollama Embeddings Adapter for LangChain"""

    def __init__(self, model: str = "nomic-embed-text"):
        self.model_name = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return ollama.embeddings(model=self.model_name, prompt=text)["embedding"]


# ============ Custom LLM Class ============
class OllamaChat:
    """Ollama LLM Adapter for LangChain"""

    def __init__(self, model: str = "deepseek-r1:1.5b"):
        self.model = model

    def invoke(self, messages: List[BaseMessage]) -> str:
        """Invoke the LLM with messages"""
        prompt = "\n".join([msg.content for msg in messages])
        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]


# ============ Document Loading ============
def load_documents() -> List[LCDocument]:
    """Load and split documents from all files in data directory"""
    all_documents = []

    # 检查数据目录是否存在
    if not os.path.exists(DATA_DIR):
        print(f"Warning: Data directory '{DATA_DIR}' not found!")
        return all_documents

    # 遍历数据目录中的所有文件
    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)

        # 跳过子目录
        if os.path.isdir(file_path):
            continue

        # 检查文件扩展名
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            print(f"Skipping unsupported file: {filename}")
            continue

        print(f"Loading: {filename}")

        try:
            # 处理 PDF 文件
            if ext == '.pdf':
                file_documents = load_pdf_file(file_path, filename)
            # 处理文本文件
            else:
                file_documents = load_text_file(file_path, filename)

            all_documents.extend(file_documents)
            print(f"  Loaded {len(file_documents)} chunks")

        except Exception as e:
            print(f"  Error loading {filename}: {e}")

    return all_documents


def load_text_file(file_path: str, filename: str) -> List[LCDocument]:
    """Load and split a text file"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    if not content.strip():
        print(f"  Warning: Empty file, skipping")
        return []

    # 切分文档（使用较小的 chunk_size 避免 embedding 超长）
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=300,
        chunk_overlap=30,
        length_function=len
    )
    chunks = text_splitter.split_text(content)

    # 创建文档对象，过滤过长的块（nomic-embed-text 最大 8192 tokens）
    return [
        LCDocument(page_content=chunk, metadata={"source": filename})
        for chunk in chunks if chunk.strip() and len(chunk) <= 2000
    ]


def load_pdf_file(file_path: str, filename: str) -> List[LCDocument]:
    """Load and split a PDF file"""
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    if not pages:
        print(f"  Warning: No content extracted from PDF")
        return []

    # 切分文档（使用较小的 chunk_size 避免 embedding 超长）
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=300,
        chunk_overlap=30,
        length_function=len
    )

    all_chunks = []
    for page in pages:
        page_num = page.metadata.get("page", 0) + 1
        chunks = text_splitter.split_text(page.page_content)
        for chunk in chunks:
            # 过滤过长的块和空块
            if chunk.strip() and len(chunk) <= 2000:
                all_chunks.append(LCDocument(
                    page_content=chunk,
                    metadata={"source": filename, "page": page_num}
                ))

    return all_chunks


# ============ FAISS Vector Index ============
def build_faiss_index(documents: List[LCDocument], embed_model: OllamaEmbeddings, force_rebuild: bool = False):
    """Build or load FAISS vector index"""
    if not force_rebuild and os.path.exists(INDEX_DIR):
        print("Loading existing FAISS index...")
        return FAISS.load_local(
            INDEX_DIR,
            embed_model,
            allow_dangerous_deserialization=True
        )

    if force_rebuild and os.path.exists(INDEX_DIR):
        print("Force rebuilding FAISS index...")
        import shutil
        shutil.rmtree(INDEX_DIR)

    print("Building FAISS vector index...")
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embed_model
    )
    vectorstore.save_local(INDEX_DIR)
    print(f"FAISS index saved to {INDEX_DIR}")
    return vectorstore


# ============ BM25 Sparse Index ============
def tokenize_chinese(text: str) -> List[str]:
    """Tokenize text with Chinese word segmentation support"""
    # 使用 jieba 进行中文分词
    words = jieba.lcut(text.lower())
    # 过滤空白和标点符号
    return [w for w in words if w.strip() and not re.match(r'^[\s\W]+$', w)]


def build_bm25_index(documents: List[LCDocument], force_rebuild: bool = False) -> dict:
    """Build or load BM25 index with Chinese segmentation"""
    if not force_rebuild and os.path.exists(BM25_PKL):
        print("Loading existing BM25 index...")
        with open(BM25_PKL, "rb") as f:
            return pickle.load(f)

    if force_rebuild and os.path.exists(BM25_PKL):
        print("Force rebuilding BM25 index...")
        os.remove(BM25_PKL)

    print("Building BM25 index with Chinese segmentation...")
    doc_texts = [doc.page_content for doc in documents]
    # 使用中文分词
    tokenized_corpus = [tokenize_chinese(doc) for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    bm25_data = {"bm25": bm25, "doc_texts": doc_texts}
    with open(BM25_PKL, "wb") as f:
        pickle.dump(bm25_data, f)
    print(f"BM25 index saved to {BM25_PKL}")
    return bm25_data


# ============ Dense Search (FAISS) ============
def dense_search(vectorstore, query: str, k: int = RETRIEVE_K) -> List[dict]:
    """Perform dense vector search using FAISS"""
    results = vectorstore.similarity_search_with_score(query, k=k)
    return [{"doc": doc, "score": score, "rank": i + 1}
            for i, (doc, score) in enumerate(results)]


# ============ Sparse Search (BM25) ============
def sparse_search(bm25, doc_texts: List[str], query: str,
                  documents: List[LCDocument], k: int = RETRIEVE_K) -> List[dict]:
    """Perform sparse keyword search using BM25 with Chinese support"""
    # 使用中文分词处理查询
    tokenized_query = tokenize_chinese(query)
    scores = bm25.get_scores(tokenized_query)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        if scores[idx] > 0:
            results.append({
                "doc": documents[idx],
                "score": scores[idx],
                "rank": rank
            })
    return results


# ============ RRF Fusion Algorithm ============
def reciprocal_rank_fusion(results: List[List[dict]], k: int = RRF_K) -> List[dict]:
    """
    Reciprocal Rank Fusion algorithm

    For each document, calculate: score = Σ 1/(k + rank)
    where rank is the position in each retriever's results.
    """
    doc_scores = {}

    for retriever_results in results:
        for rank, item in enumerate(retriever_results, start=1):
            doc_key = item["doc"].page_content
            if doc_key not in doc_scores:
                doc_scores[doc_key] = {"doc": item["doc"], "rrf_score": 0.0}
            doc_scores[doc_key]["rrf_score"] += 1.0 / (k + rank)

    # Sort by RRF score
    fused = sorted(doc_scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return fused


# ============ Hybrid Search ============
def hybrid_search(vectorstore, bm25_data: dict, documents: List[LCDocument],
                  query: str) -> List[LCDocument]:
    """Perform hybrid search combining dense and sparse retrieval"""
    bm25 = bm25_data["bm25"]
    doc_texts = bm25_data["doc_texts"]

    # Parallel retrieval
    dense_results = dense_search(vectorstore, query)
    sparse_results = sparse_search(bm25, doc_texts, query, documents)

    print(f"\nDense search returned {len(dense_results)} results")
    print(f"Sparse search returned {len(sparse_results)} results")

    # Handle empty sparse results
    if not sparse_results:
        return [item["doc"] for item in dense_results[:FUSION_K]]

    # RRF fusion
    fused = reciprocal_rank_fusion([dense_results, sparse_results])
    return [item["doc"] for item in fused[:FUSION_K]]


# ============ RAG Pipeline ============
def rag_query(query: str, vectorstore, bm25_data: dict,
              documents: List[LCDocument], llm: OllamaChat) -> str:
    """Complete RAG pipeline"""
    print(f"\n{'='*50}")
    print(f"Query: {query}")
    print(f"{'='*50}")

    # Hybrid search
    relevant_docs = hybrid_search(vectorstore, bm25_data, documents, query)

    print(f"\nRetrieved {len(relevant_docs)} documents after RRF fusion")

    # Build context
    context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

    # Build prompt
    prompt = f"""基于以下上下文回答问题。如果上下文中没有相关信息，请说明。

上下文:
{context}

---
问题: {query}

请用中文回答:"""

    # Generate answer
    print("\nGenerating answer...")
    response = llm.invoke([type('obj', (object,), {'content': prompt})])

    return response, relevant_docs


# ============ Main ============
def main():
    import argparse

    parser = argparse.ArgumentParser(description="RAG Tutorial: FAISS + BM25 + RRF Hybrid Search")
    parser.add_argument("query", nargs="?", help="Query text (optional, will enter interactive mode if not provided)")
    parser.add_argument("--rebuild", "-r", action="store_true", help="Force rebuild indexes (use when documents are updated)")
    args = parser.parse_args()

    print("=" * 60)
    print("RAG Tutorial: FAISS + BM25 + RRF Hybrid Search")
    print("=" * 60)

    # Initialize models
    print("\nInitializing models...")
    embed_model = OllamaEmbeddings(model="nomic-embed-text")
    llm = OllamaChat(model="deepseek-r1:1.5b")

    # Load documents
    print("\nLoading documents...")
    documents = load_documents()
    print(f"Total: {len(documents)} document chunks")

    if len(documents) == 0:
        print("\nError: No documents found! Please add .txt, .md or .pdf files to the 'data/' directory.")
        return

    # Build indexes
    print("\nBuilding indexes...")
    vectorstore = build_faiss_index(documents, embed_model, force_rebuild=args.rebuild)
    bm25_data = build_bm25_index(documents, force_rebuild=args.rebuild)

    # Single query mode
    if args.query:
        response, sources = rag_query(args.query, vectorstore, bm25_data, documents, llm)
        print("\n" + "-" * 60)
        print("Answer:")
        print("-" * 60)
        print(response)
        print("\n" + "-" * 60)
        print("Sources:")
        print("-" * 60)
        for i, doc in enumerate(sources, 1):
            preview = doc.page_content[:100].replace('\n', ' ')
            source_file = doc.metadata.get("source", "unknown")
            print(f"{i}. [{source_file}] {preview}...")
        return

    # Interactive query loop
    print("\n" + "=" * 60)
    print("System ready! Enter your questions (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            query = input("\n> ").strip()
        except EOFError:
            break

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not query:
            continue

        try:
            response, sources = rag_query(query, vectorstore, bm25_data, documents, llm)

            print("\n" + "-" * 60)
            print("Answer:")
            print("-" * 60)
            print(response)

            print("\n" + "-" * 60)
            print("Sources:")
            print("-" * 60)
            for i, doc in enumerate(sources, 1):
                preview = doc.page_content[:100].replace('\n', ' ')
                source_file = doc.metadata.get("source", "unknown")
                print(f"{i}. [{source_file}] {preview}...")
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()
