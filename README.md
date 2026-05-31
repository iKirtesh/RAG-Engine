# 🦜🔗 LangChain Semantic RAG Web Application

Welcome to this premium, unified **Retrieval-Augmented Generation (RAG) Web Application**! This project implements a complete document-query sandbox where a Python **Flask** backend manages a LangChain-powered RAG pipeline, serving a gorgeous, responsive **Vanilla HTML5/CSS3/JS Web UI** directly to the browser. 

The entire system is self-contained: **no Node.js, Vite, React, or npm build layers are required!** It launches from a single command and loads instantly.

---

## 🏗️ Architecture & Features

```mermaid
graph TD
  User[Browser UI] -->|1. Upload File / POST /api/upload| Server[Flask API Server]
  Server -->|2. Ingest Document bytes| Engine[RAG Engine]
  Engine -->|3. PyPDF / Text Extractor| Extractor[Raw Document Text]
  Extractor -->|4. Recursive Splitter| Chunks[Text Chunks]
  Chunks -->|5. Google Embeddings / models/embedding-001| VectorStore[In-Memory Vector Store]
  
  User -->|6. Query Question / POST /api/query| Server
  Server -->|7. Similarity Search| VectorStore
  VectorStore -->|8. Matched Chunks + Scores| Server
  Server -->|9. cited Prompt Context + Gemini 2.5 Flash| LLM[Google Generative AI]
  LLM -->|10. cited Q&A Answer| Server
  Server -->|11. JSON Response payload| User
  User -->|12. Render interface| Sources[RAG Dialogue Chat + Retrieved Sources Visualizer]
```

### Key Highlights
1. **Dashed Drag & Drop Ingestor**: An animated drag-and-drop file uploader supporting PDFs (using `pypdf`) or plain `.txt` documents. Includes AJAX loading bars and green validation badges.
2. **Retrieved Sources Visualizer**: An advanced tabbed interface rendering the exact source text segments, page citations, and **cosine similarity percentages** (e.g. `94.2% Similarity`) the vector store retrieved matching the last prompt.
3. **Interactive Citation Badges**: Injected citations (e.g. `[Source 1]`) in the chat bubbles render as glowing badge buttons. Clicking a badge automatically transitions you to the **Retrieved Sources** tab and scrolls the corresponding source card into view with a smooth highlighting pulse!
4. **Pure Python/Flask Environment**: Full-stack application running on standard Flask routing templates, with **zero Node package overhead**.
5. **Smart Fallback (Mock Mode)**: Gracefully boots into a deterministic simulated RAG mode if no active Google API Key is provided.

---

## 🚀 Getting Started

### 1. Setup Environment Credentials
Copy the template environment file:
```bash
cp .env.example .env
```
Open `.env` and verify that your `GOOGLE_API_KEY` is active.

*(Note: If you do not specify a key, the system automatically falls back to Mock Mode so you can still experience all visual features immediately!)*

### 2. Start the Application
Install dependencies and launch the Flask server using `uv`:
```bash
uv run python app.py
```

### 3. Open the Dashboard
Once the server starts up, open your web browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📂 Project Structure

```
d:/Agentic AI/rag/
├── .env              # Google Gemini API key
├── pyproject.toml    # Declares backend package dependencies (Flask, LangChain, pypdf, etc.)
├── README.md         # Full documentation
├── rag_engine.py     # Core RAG pipeline text loading, recursive splitting, and retriever QA
├── app.py            # Flask API server & home UI template serving
└── templates/
    └── index.html    # Gorgeous, unified dashboard (HTML, Premium HSL CSS, and SSE JS client)
```
