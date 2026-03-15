# Financial Analysis ChatBot

An intelligent, modular AI assistant designed for financial analysis. It seamlessly integrates RAG (Retrieval-Augmented Generation) for analyzing local financial documents (PDF/TXT) with autonomous live Web Search (via DuckDuckGo) for real-time stock market data and world events.

## Features
- **RAG Integration**: Upload financial reports or company documents to query against them securely.
- **Agentic Web Search**: The LLM autonomously triggers live web searches when asked about current market data or news it was not trained on.
- **Dynamic Response Modes**: Easily toggle between "Concise" and "Detailed" response lengths via the sidebar.

## Setup Instructions

1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your API keys:
   ```env
   OPENROUTER_API_KEY=your_key_here
   ```
   *(Note: The codebase supports OpenAI, Groq, and Gemini as well. You can adjust `models/llm.py` accordingly).*

4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Stack
- Frontend: Streamlit
- LLM Orchestration: LangChain
- Embeddings: HuggingFace (`all-MiniLM-L6-v2`)
- Vector Store: FAISS
- Search Tool: DuckDuckGo

*Developed as part of the NeoStats AI Engineer use case.*
