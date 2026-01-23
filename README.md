# LangChain Gemini Multi-Agent System

A LangChain-based **multi-agent system** powered by **Google Gemini (AI Studio)**, demonstrating tool calling, streaming responses, and task decomposition using multiple tools.

## 🚀 Features
- **Multi-agent architecture** using LangChain agents
- **Tool calling** with structured schemas
- **Streaming responses** for real-time outputs
- Built using **Gemini 2.5 Flash** via Google AI Studio
- Environment-safe API key handling

## 🧠 Integrated Tools
The agent can dynamically decide when to invoke tools based on user intent:

- 🔍 **Tavily Search Tool**  
  Used for retrieving **real-time information** (e.g., current AI news, latest updates).

- 🧮 **Calculator Tool**  
  Performs safe arithmetic and mathematical evaluations (e.g., `2 + 2`, expressions).

- 🌦️ **GetWeather Tool**  
  Returns weather information for a given location.

## 🧩 Example Capabilities
- “Get the latest AI news from OpenAI and calculate 2 + 2”
- “Search recent AI trends and summarize them”
- “Check weather and perform calculations in a single query”

The agent automatically selects the correct tools and combines their outputs into a final response.

## 🛠️ Tech Stack
- Python
- LangChain
- Google Gemini (AI Studio API)
- Groq 
- Tavily Search API
- uv (Python package manager)

## ⚙️ Setup

```bash
uv pip install -r requirements.txt
export GOOGLE_API_KEY=your_api_key_here
export TAVILY_API_KEY=your_tavily_key_here
python main.py
