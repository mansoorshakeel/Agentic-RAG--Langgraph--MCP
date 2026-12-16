"""
LangGraph agent backend used by `frontend.py`.

Gives the Streamlit app:
  - chatbot                    compiled LangGraph agent (tool calling + SQLite memory)
  - ingest_pdf(...)            index an uploaded PDF for one chat thread (RAG)
  - retrieve_all_threads()     list saved conversation thread ids
  - thread_document_metadata() info about the PDF indexed for a thread

Every chat thread gets its own FAISS index, so a document uploaded in one
conversation is never used to answer questions in another.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
from typing import Annotated, Any, Dict, Optional, TypedDict

import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# -------------------------------------------------------------------
# Config (all overridable from .env)
# -------------------------------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3-flash-preview")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHAT_DB_PATH = os.getenv("CHAT_DB_PATH", "chatbot.db")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))

SYSTEM_PROMPT = (
    "You are a helpful assistant. If the user asks about an uploaded document, "
    "call `rag_tool` and answer only from what it returns, citing page numbers. "
    "Use the other tools for live information. If you don't know, say so."
)

# -------------------------------------------------------------------
# Per-thread document stores (in memory)
# -------------------------------------------------------------------
_THREAD_STORES: Dict[str, FAISS] = {}
_THREAD_META: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_embeddings = None


def _get_embeddings():
    """Load the embedding model lazily, on the first PDF upload."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> Dict[str, Any]:
    """Split, embed and index a PDF for one chat thread. Returns a summary."""
    if not file_bytes:
        raise ValueError("Empty file.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        docs = PyPDFLoader(tmp_path).load()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    for d in docs:
        d.metadata["source"] = filename or "uploaded.pdf"

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(docs)
    if not chunks:
        raise ValueError("No extractable text found in this PDF (it may be a scanned image).")

    store = FAISS.from_documents(chunks, _get_embeddings())
    summary = {
        "filename": filename or "uploaded.pdf",
        "documents": len(docs),
        "chunks": len(chunks),
    }
    with _LOCK:
        _THREAD_STORES[str(thread_id)] = store
        _THREAD_META[str(thread_id)] = summary
    return summary


def thread_document_metadata(thread_id: str) -> Dict[str, Any]:
    """Return {filename, documents, chunks} for the PDF indexed in this thread, or {}."""
    return dict(_THREAD_META.get(str(thread_id), {}))


# -------------------------------------------------------------------
# Tools
# -------------------------------------------------------------------
@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Search the PDF uploaded in this chat and return the most relevant passages."""
    thread_id = str((config or {}).get("configurable", {}).get("thread_id", ""))
    store = _THREAD_STORES.get(thread_id)
    if store is None:
        return {"error": "No document has been uploaded in this chat yet."}
    docs = store.similarity_search(query, k=RAG_TOP_K)
    return {
        "context": [d.page_content for d in docs],
        "sources": [
            {"file": d.metadata.get("source"), "page": d.metadata.get("page")} for d in docs
        ],
    }


search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """Get the latest stock price for a ticker symbol such as 'AAPL' or 'TSLA'."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHA_VANTAGE_API_KEY is not set."}
    r = requests.get(
        "https://www.alphavantage.co/query",
        params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
        timeout=15,
    )
    return r.json()


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Basic arithmetic on two numbers. operation: add, sub, mul or div."""
    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b if b != 0 else None,
    }
    if operation not in ops:
        return {"error": f"Unsupported operation '{operation}'."}
    result = ops[operation](first_num, second_num)
    if result is None:
        return {"error": "Division by zero."}
    return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}


tools = [rag_tool, search_tool, get_stock_price, calculator]

# -------------------------------------------------------------------
# Graph
# -------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(model=LLM_MODEL)
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = [("system", SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [llm_with_tools.invoke(messages)]}


conn = sqlite3.connect(database=CHAT_DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads() -> list:
    """All conversation thread ids saved in the SQLite checkpointer."""
    threads = []
    for checkpoint in checkpointer.list(None):
        tid = checkpoint.config["configurable"]["thread_id"]
        if tid not in threads:
            threads.append(tid)
    return threads
