# Agentic RAG Chatbot: LangGraph + MCP

A conversational AI agent built with **LangGraph**. It remembers each conversation across sessions, answers questions about PDFs you upload (RAG), and calls external tools, including tools served over the **Model Context Protocol (MCP)**. It has a **Streamlit** chat UI.

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C) ![MCP](https://img.shields.io/badge/MCP-tools-6E56CF) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)

## Features

- **Agent graph in LangGraph.** A typed `ChatState` flows through a chat node. With tools enabled, LangGraph's `ToolNode` and `tools_condition` let the model decide when to call a tool and loop back with the result.
- **Persistent memory.** Conversations are checkpointed to SQLite (`SqliteSaver` / `AsyncSqliteSaver`), keyed by `thread_id`. Each chat thread can be reopened later.
- **Multi-thread chat UI.** The Streamlit frontend lets you start new chats, switch between saved threads, and reload their history.
- **RAG over your documents.** Upload a PDF; it is chunked, embedded and attached to that chat thread, so answers are grounded in your document.
- **Tool calling:**
  - Web search (DuckDuckGo)
  - A live stock-price lookup tool
  - **MCP tools** loaded at runtime with `MultiServerMCPClient`, over both `stdio` and `streamable_http` transports, so new tool servers can be added without changing agent code
- **Pluggable models.** Built on LangChain chat models (Google Gemini, OpenAI, Groq), so you can switch providers through configuration.

## Architecture

```
Streamlit UI ──► LangGraph agent ──► LLM (Gemini / OpenAI)
     │                 │      ▲
     │                 ▼      │ tool results
     │            ToolNode: web search · stock price · MCP servers
     │
     └── thread_id ──► SQLite checkpointer (conversation memory)
```

## Run it

```bash
# with uv (recommended)
uv sync
# or: pip install -r requirement.txt

# set your keys in a .env file
GOOGLE_API_KEY=...
OPENAI_API_KEY=...

streamlit run agents/frontend.py
```

## Tech stack

Python · LangGraph · LangChain · MCP (langchain-mcp-adapters) · Google Gemini · OpenAI · Groq · FAISS · sentence-transformers · SQLite · Streamlit · uv

---

Built by **Mansoor Shakeel** · [Portfolio](https://mansoorshakeel.github.io) · [LinkedIn](https://www.linkedin.com/in/mansoorshakeel0/)
